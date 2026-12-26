"""Real-Tk regression for material filters, tags, filtered batch edits and history.

The test deliberately operates the Treeview with pointer coordinates.  Directly
calling the tag/filter methods used to miss the Windows popup and column-hit
paths that users actually use.
"""
from __future__ import annotations

import json
import time
import tempfile
import hashlib
from pathlib import Path
import tkinter as tk

import numpy as np
import tifffile
from PIL import ImageGrab


def _pump(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.update_idletasks()
        app.update()
        time.sleep(.01)


def _cell_click(app, tree, iid: str, column: str, button: int = 1) -> None:
    """Click a real Treeview cell after lifting the tested Tk window."""
    app.attributes("-topmost", True)
    app.lift()
    _pump(app, .05)
    box = tree.bbox(iid, column)
    assert box, (iid, column, tree.get_children())
    x, y, width, height = box
    x += max(2, width // 2)
    y += max(2, height // 2)
    root_x, root_y = tree.winfo_rootx() + x, tree.winfo_rooty() + y
    hit = tree.winfo_containing(root_x, root_y)
    assert hit is tree, ("Treeview was obscured", tree.winfo_ismapped(), tree.winfo_geometry(), box, hit)
    # The list deliberately opens its colour picker on left-release and
    # right-press.  Sending an extra synthetic counterpart causes Tk's popup
    # grab to dismiss itself before we can inspect its command.
    sequence = "<ButtonPress-3>" if button == 3 else "<ButtonRelease-1>"
    tree.event_generate(sequence, x=x, y=y, rootx=root_x, rooty=root_y)


def _toolbar_click(app, widget) -> None:
    """Exercise the real bottom-toolbar hit target by screen coordinates."""
    active_hint = getattr(app, "_active_action_hint", None)
    if active_hint is not None:
        active_hint.hide()
    app.attributes("-topmost", True)
    app.lift()
    _pump(app, .04)
    x = max(2, widget.winfo_width() // 2)
    y = max(2, widget.winfo_height() // 2)
    root_x, root_y = widget.winfo_rootx() + x, widget.winfo_rooty() + y
    hit = widget.winfo_containing(root_x, root_y)
    assert hit is widget, (
        "toolbar control was obscured", str(widget), str(hit),
        (widget.winfo_rootx(), widget.winfo_rooty(), widget.winfo_width(), widget.winfo_height()),
        (widget.master.winfo_width(), widget.master.winfo_height(),
         widget.master.master.winfo_width(), widget.master.master.winfo_height()),
    )
    widget.event_generate("<ButtonPress-1>", x=x, y=y, rootx=root_x, rooty=root_y)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y, rootx=root_x, rooty=root_y)


def _shortcut(widget, sequence: str) -> None:
    widget.focus_force()
    widget.event_generate(sequence)


def _wait_quiet(app, seconds: float = 1.7) -> None:
    """Run through both historic delayed-preview windows before assertions."""
    _pump(app, seconds)
    assert app.background_tasks.active_count("global_preview_task") == 0
    assert app.background_tasks.active_count("exact_preview_task") == 0
    assert app.background_tasks.active_count("object_roi") == 0
    assert app.global_exact_after_id is None


def run_smoke(app):
    from meteor_composer import Stroke

    app.show_composite_workspace()
    app.geometry("1500x1000+20+20")
    _pump(app, .2)
    artifact_dir = Path("review-artifacts/ui-simplify")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        app.autosave_path = root / "autosave.json"
        app.active_project_path = None
        inputs = root / "inputs"
        inputs.mkdir()
        frame = np.full((80, 120, 3), 3500, np.uint16)
        tifffile.imwrite(root / "base.tif", frame)
        for name in ("a", "b", "c"):
            tifffile.imwrite(inputs / f"{name}.tif", frame)
        app.source_dir.set(str(inputs))
        app.base_dir.set(str(root / "base.tif"))
        app.output_mode.set("combined")
        app.composite_workflow.next_button.invoke()
        _pump(app, 1.7)
        if not app.material_panel_visible:
            _toolbar_click(app, app.material_toggle_button)
            _pump(app, .12)
        assert app.material_panel_visible and app.material_panel.winfo_ismapped(), (
            app.material_panel_visible, app.material_panel.winfo_ismapped(), app.body_panes.panes(), app.winfo_width(),
            app.composite_panel.winfo_ismapped(), app.body_panes.winfo_ismapped(), app.body_panes.winfo_geometry(),
            app.canvas_host.winfo_ismapped(), app.paths_panel.winfo_ismapped())

        keys = [str(path) for path in app.files]
        # a has a grouped, locked logical meteor; b has an ordinary meteor;
        # c is an eraser only.  The batch must touch the first two but not the
        # erase entry or unrelated saturation/source fields.
        group = "group-a"
        app.strokes = {
            keys[0]: [
                Stroke([(.2, .4), (.5, .3)], 12, 3, group_id=group, locked=True,
                       source_mode="aligned", saturation_override=120),
                Stroke([(.5, .3), (.7, .2)], 12, 3, group_id=group, locked=True,
                       source_mode="aligned", saturation_override=120),
            ],
            keys[1]: [Stroke([(.2, .3), (.5, .4)], 12, 3, source_mode="original")],
            keys[2]: [Stroke([(.3, .3), (.4, .4)], 15, 2, erase=True)],
        }
        app.original_sources = {key: inputs / (Path(key).stem + ".tif") for key in keys}
        app.use_original_sources = {keys[1]}
        app.alignment_statuses = {keys[1]: "需复查"}
        browser = app.material_list
        browser.refresh()
        assert [browser.filter_buttons[name].cget("text") for name in ("来源", "状态", "颜色")] == [
            "来源 ▾", "状态 ▾", "色 ▾",
        ]
        assert all(getattr(browser.filter_buttons[name], "_keep_text_action", False)
                   for name in ("来源", "状态", "颜色"))
        initial_export_state = app._project_data()
        view = (app.display_box, app.canvas_center_x, app.canvas_center_y,
                app.canvas.winfo_width(), app.canvas.winfo_height())

        # Genuine left/right cell coordinates must both land in the colour
        # column.  The normal Tk popup is modal on Windows, so the callback is
        # replaced only for this pointer-route assertion; command/persistence
        # is tested immediately below through the production setter.
        clicked_colours = []
        original_colour_menu = browser._color_menu
        browser._color_menu = lambda event, key: clicked_colours.append(key)
        _cell_click(app, browser.tree, "0", "color")
        _cell_click(app, browser.tree, "1", "color", button=3)
        browser._color_menu = original_colour_menu
        assert clicked_colours == [keys[0], keys[1]]
        app.set_material_color_tag(keys[0], "red")
        app.set_material_color_tag(keys[1], "blue")
        assert app.material_color_tags == {keys[0]: "red", keys[1]: "blue"}
        assert browser.tree.item("0", "values")[1] == ""
        assert browser.tree.item("1", "values")[1] == ""
        assert browser.tree.item("0", "image") and browser.tree.item("1", "image")
        assert browser.tree.item("1", "tags") == ("review",)
        source_switches = []
        original_switch = app.switch_photo_source
        app.switch_photo_source = lambda iid: source_switches.append(iid)
        _cell_click(app, browser.tree, "0", "switch")
        app.switch_photo_source = original_switch
        assert source_switches == ["0"], "source action no longer targets the switch column"

        # The image controls are a real fixed bottom toolbar.  Its own row is
        # below the canvas host; no old top control bar remains to steal image
        # height.  Click the actual screen coordinates for filtered navigation.
        toolbar = app.canvas_toolbar
        assert toolbar.winfo_rooty() >= app.canvas_host.winfo_rooty() + app.canvas_host.winfo_height()
        assert app.canvas_nav_previous_button.winfo_ismapped()
        assert app.canvas_nav_next_button.winfo_ismapped()
        assert app.canvas_navigation_label.get() == "1 / 3"
        assert app.canvas_nav_previous_button.instate(["disabled"])
        _toolbar_click(app, app.canvas_nav_next_button)
        _pump(app, .12)
        assert app.tree.selection() == ("1",) and app.canvas_navigation_label.get() == "2 / 3"
        _toolbar_click(app, app.canvas_nav_previous_button)
        _pump(app, .12)
        assert app.tree.selection() == ("0",) and app.canvas_nav_previous_button.instate(["disabled"])

        # A one-result and an empty visible set have deterministic navigation.
        browser.color_filters.clear()
        browser.color_filters.add("blue")
        browser.refresh()
        _pump(app, .08)
        assert browser.filtered_keys() == [keys[1]]
        assert app.tree.selection() == ("1",) and app.canvas_navigation_label.get() == "1 / 1"
        assert app.canvas_nav_previous_button.instate(["disabled"])
        assert app.canvas_nav_next_button.instate(["disabled"])
        browser.color_filters.clear()
        browser.color_filters.add("purple")
        browser.refresh()
        _pump(app, .05)
        assert app.canvas_navigation_label.get() == "0 / 0"
        assert app.canvas_nav_previous_button.instate(["disabled"])
        assert app.canvas_nav_next_button.instate(["disabled"])
        browser.color_filters.clear()
        browser.refresh()
        _pump(app, .08)
        assert app.canvas_navigation_label.get() == "2 / 3", "visible-order position must survive filter reset"

        # Bottom view/tool actions keep the viewport allocation and normalized
        # center stable.  The fit action remains active through a resize and a
        # manual zoom explicitly exits that state.
        def canvas_state():
            height, width = app.preview_rgb.shape[:2]
            return (app.display_box, app.canvas_center_x / width, app.canvas_center_y / height,
                    app.canvas.winfo_width(), app.canvas.winfo_height(), app.canvas_zoom)
        def toolbar_command(widget, menu_index: int):
            if widget.winfo_width() > 5:
                _toolbar_click(app, widget)
            else:
                app.canvas_toolbar_more_menu.invoke(menu_index)
        before_view = canvas_state()
        # A genuinely narrow center column keeps one row and exposes views in
        # the toolbar's overflow menu.  Wider panes expose the same command as
        # a direct radio target.
        if app.canvas_view_buttons["source"].winfo_width() > 5:
            _toolbar_click(app, app.canvas_view_buttons["source"])
        else:
            assert app.canvas_toolbar_more.winfo_ismapped()
            app.canvas_toolbar_more_menu.invoke(0)  # 素材
        _pump(app, .12)
        after_view = canvas_state()
        assert app.view_mode.get() == "source"
        assert before_view[:5] == after_view[:5], "view button changed the canvas viewport"
        app.control_notebook.select(app.blend_tools_tab)
        app.status.set("底栏状态测试")
        _pump(app, .06)
        assert after_view[:5] == canvas_state()[:5], "tab/status text changed canvas viewport"
        # Start deliberately smaller so the following resize has a measurable
        # viewport increase even on hosts that cap the requested maximized size.
        app.geometry("1100x820+20+20")
        _pump(app, .16)
        toolbar_command(app.canvas_fit_button, 5)
        _pump(app, .08)
        fit_before_resize = app.canvas_zoom
        app.geometry("1500x1000+20+20")
        _pump(app, .22)
        assert app.canvas_fit_mode and app.canvas_zoom >= fit_before_resize
        assert app.canvas_zoom == app._canvas_fit_scale()
        app._canvas_zoom_by(1.25)
        assert not app.canvas_fit_mode
        app.geometry("1500x1000+20+20")
        _pump(app, .12)

        # Every bottom-toolbar action has the promised accelerator in its
        # tooltip/click hint.  Actions are generated on the real focused Tk
        # canvas; text input focus must suppress them.
        from action_icons import hint_text
        expected_hints = {
            app.canvas_nav_previous_button: "PageUp",
            app.canvas_nav_next_button: "PageDown",
            app.canvas_fit_button: "F",
            app.hand_tool_button: "P",
            app.canvas_zoom_out_button: "-",
            app.canvas_zoom_in_button: "+",
            app.canvas_actual_size_button: "1",
            app.region_clear_tool_button: "R",
            app.force_refresh_button: "F5",
        }
        assert all(value in hint_text(widget) for widget, value in expected_hints.items())
        _shortcut(app.canvas, "<KeyPress-Prior>")
        _pump(app, .05)
        assert app.tree.selection() == ("0",)
        _shortcut(app.canvas, "<KeyPress-Next>")
        _pump(app, .05)
        assert app.tree.selection() == ("1",)
        for sequence, expected_mode in (
            ("<Control-KeyPress-1>", "source"), ("<Control-KeyPress-2>", "base"),
            ("<Control-KeyPress-3>", "blend"), ("<Control-KeyPress-4>", "labeled"),
        ):
            _shortcut(app.canvas, sequence)
            _pump(app, .05)
            assert app.view_mode.get() == expected_mode
        _shortcut(app.canvas, "<KeyPress-f>")
        _pump(app, .05)
        assert app.canvas_fit_mode and "F" in app.status.get()
        _shortcut(app.canvas, "<KeyPress-p>")
        assert app.hand_tool.get() and "P" in app.status.get()
        _shortcut(app.canvas, "<KeyPress-r>")
        assert app.selected_canvas_tool.get() == "region_clear" and "R" in app.status.get()
        _shortcut(app.canvas, "<KeyPress-1>")
        assert not app.canvas_fit_mode and "1" in app.status.get()
        zoom_before = app.canvas_zoom
        _shortcut(app.canvas, "<KeyPress-plus>")
        _pump(app, .03)
        assert app.canvas_zoom > zoom_before
        app.view_mode.set("blend")
        app._view_mode_changed()
        _wait_quiet(app)
        assert not app.force_refresh_active
        refresh_generation = app.global_preview_generation
        _shortcut(app.canvas, "<KeyPress-F5>")
        _pump(app, .03)
        assert app.global_preview_generation > refresh_generation and app.force_refresh_active
        assert "F5" in app.status.get()
        refreshed_generation = app.global_preview_generation
        _shortcut(app.canvas, "<KeyPress-F5>")
        assert app.global_preview_generation == refreshed_generation, "F5 queued duplicate full refresh"
        app.hand_tool.set(False)
        entry = tk.Entry(app.canvas_toolbar)
        entry.place(x=-500, y=-500, width=1, height=1)
        entry.focus_force()
        mode_before, hand_before = app.view_mode.get(), app.hand_tool.get()
        _shortcut(entry, "<KeyPress-p>")
        _shortcut(entry, "<Control-KeyPress-3>")
        _shortcut(entry, "<KeyPress-F5>")
        _pump(app, .04)
        assert (app.view_mode.get(), app.hand_tool.get()) == (mode_before, hand_before)
        assert app.global_preview_generation == refreshed_generation
        entry.destroy()
        assert app.canvas_fit_button._action_key == "fit"
        assert app.region_clear_tool_button._action_key == "region_select"
        assert app.canvas_fit_button.cget("image") != app.region_clear_tool_button.cget("image")
        app.view_mode.set("blend")
        app._view_mode_changed()
        _wait_quiet(app)
        app.attributes("-topmost", True)
        app.lift()
        _pump(app, .08)
        canvas_bbox = (app.winfo_rootx(), app.winfo_rooty(),
                       app.winfo_rootx() + app.winfo_width(), app.winfo_rooty() + app.winfo_height())
        ImageGrab.grab(bbox=canvas_bbox).save(artifact_dir / "canvas-bottom-toolbar.png")

        # Use the menu commands, not direct set mutation, for OR and AND.
        view = (app.display_box, app.canvas_center_x, app.canvas_center_y,
                app.canvas.winfo_width(), app.canvas.winfo_height())
        browser.reset()
        browser.refresh()
        browser.filter_menus["来源"].invoke(1)  # 原始图
        assert browser.filtered_keys() == [keys[1]]
        browser.filter_menus["颜色"].invoke(0)  # 红
        assert browser.filtered_keys() == [keys[0], keys[1]], (
            "default is OR", browser.filtered_keys(), browser.source_filters,
            browser.color_filters, browser.match_all.get(),
        )
        browser.match_all.set(True)
        browser.refresh()
        assert browser.filtered_keys() == [], "AND requires both source and colour"
        browser.filter_menus["颜色"].invoke(4)  # 蓝, original + blue
        assert browser.filtered_keys() == [keys[1]]
        browser.match_all.set(False)
        browser.search.set("b")
        assert browser.filtered_keys() == [keys[1]]
        assert browser.summary.get() == "1 张 / 1 颗"
        assert browser.filtered_keys() == browser.filtered_keys(), "stable ordering"
        # Clearing filters must clear the visible menu ticks too.
        browser.reset()
        assert not any(variable.get() for variable in browser.filter_variables.values())
        browser.refresh()
        assert browser.filtered_keys() == keys
        assert browser.summary.get() == "3 张 / 2 颗"

        # Filters only present navigation: all masks and export data remain.
        assert all(key in app._project_data()["strokes"] for key in keys)
        assert initial_export_state["strokes"] == app._project_data()["strokes"]
        assert view == (app.display_box, app.canvas_center_x, app.canvas_center_y,
                        app.canvas.winfo_width(), app.canvas.winfo_height())

        # Snapshot the red selection and execute the actual batch handler.
        app.set_material_color_tag(keys[0], "red")
        browser.color_filters.add("red")
        browser.refresh()
        app.current_path = app.files[0]
        assert app.filtered_meteor_references() == [(keys[0], 0)]
        roi_references = []
        old_incremental = app._incremental_recomposed_object_image
        old_commit = app._commit_incremental_global_preview
        app._incremental_recomposed_object_image = lambda reference, *a, **k: (roi_references.append(reference) or None)
        app._commit_incremental_global_preview = lambda *a, **k: None
        app.batch_brightness.set(135)
        app._batch_adjustment_changed("brightness_override")
        app._incremental_recomposed_object_image = old_incremental
        app._commit_incremental_global_preview = old_commit
        assert roi_references == [(keys[0], 0)], "only current-photo group may request an ROI"
        assert all(item.brightness_override == 135 for item in app.strokes[keys[0]])
        assert all(item.locked for item in app.strokes[keys[0]])
        assert all(item.saturation_override == 120 for item in app.strokes[keys[0]])
        assert app.strokes[keys[1]][0].brightness_override is None
        assert app.strokes[keys[2]][0].brightness_override is None

        # One cross-photo undo/redo restores the same logical group.  The
        # selected image deliberately differs from the anchor edit image.
        app.view_mode.set("blend")
        app.current_path = app.files[1]
        app.undo_stroke()
        assert all(item.brightness_override is None for item in app.strokes[keys[0]])
        app.redo_stroke()
        assert all(item.brightness_override == 135 for item in app.strokes[keys[0]])
        app.restore_filtered_auto()
        assert all(item.brightness_override is None and item.background_cleanup_override is None for item in app.strokes[keys[0]])
        assert all(item.saturation_override == 120 for item in app.strokes[keys[0]])

        # A real slider gesture freezes the logical-meteor snapshot.  Changing
        # the colour filter between two drag motions must not redirect the
        # second motion to b; the entire gesture remains one undo operation.
        app.edit_history.clear()
        app.edit_redo.clear()
        app.last_edit_key = None
        app.current_path = app.files[0]
        browser.source_filters.clear()
        browser.status_filters.clear()
        browser.color_filters = {"red"}
        browser.match_all.set(False)
        browser.search.set("")
        browser.refresh()
        app.control_notebook.select(app.blend_tools_tab)
        _pump(app, .08)
        slider = app.batch_brightness_scale
        assert slider.winfo_ismapped()
        midpoint = max(2, slider.winfo_height() // 2)
        slider.event_generate("<ButtonPress-1>", x=max(3, slider.winfo_width() // 3), y=midpoint)
        slider.event_generate("<B1-Motion>", x=max(4, slider.winfo_width() // 2), y=midpoint)
        # Tk's synthetic motion does not always update the themed Windows
        # scale value, so set the same scale widget for a deterministic first
        # drag sample; its production command callback still runs.
        slider.set(135)
        _pump(app, .08)
        first_drag_value = app.strokes[keys[0]][0].brightness_override
        assert first_drag_value is not None and app.strokes[keys[1]][0].brightness_override is None
        browser.color_filters = {"blue"}
        browser.refresh()
        slider.event_generate("<B1-Motion>", x=max(5, slider.winfo_width() * 2 // 3), y=midpoint)
        slider.set(165)
        _pump(app, .08)
        second_drag_value = app.strokes[keys[0]][0].brightness_override
        slider.event_generate("<ButtonRelease-1>", x=max(5, slider.winfo_width() * 2 // 3), y=midpoint)
        assert second_drag_value is not None and second_drag_value != first_drag_value
        assert app.strokes[keys[1]][0].brightness_override is None
        assert app.batch_adjustment_gesture_field is None and not app.batch_adjustment_gesture_refs
        anchor = app.last_edit_key
        assert anchor and len(app.edit_history[anchor]) == 1
        assert set(app.edit_history[anchor][-1][2]["states"]) == {keys[0]}
        app.current_path = app.files[1]
        app.undo_stroke()
        assert app.strokes[keys[0]][0].brightness_override is None
        app.redo_stroke()
        assert app.strokes[keys[0]][0].brightness_override == second_drag_value
        browser.color_filters = {"red"}
        browser.refresh()
        app.restore_filtered_auto()
        _wait_quiet(app)

        # Persist in the isolated autosave, then apply exactly what a restart
        # would read.  This catches tags/history being left out of project data.
        app._write_autosave()
        restored = json.loads(app.autosave_path.read_text(encoding="utf-8"))
        assert restored["material_color_tags"][keys[0]] == "red"
        assert len(restored["strokes"][keys[0]]) == 2
        assert restored["strokes"][keys[0]][0]["saturation_override"] == 120
        app.material_color_tags.clear()
        app._apply_project_data(restored)
        assert app.material_color_tags[keys[0]] == "red"

        # The inspector must default to the batch controls; selecting a meteor
        # opens the separate inspector where advanced/source controls remain
        # behind "更多".
        assert not app.blend_advanced.winfo_ismapped()
        app.control_notebook.select(app.blend_tools_tab)
        app.attributes("-topmost", True)
        app.lift()
        _pump(app, .08)
        bbox = (app.winfo_rootx(), app.winfo_rooty(),
                app.winfo_rootx() + app.winfo_width(), app.winfo_rooty() + app.winfo_height())
        ImageGrab.grab(bbox=bbox).save(artifact_dir / "filtered-batch-inspector.png")
        app._toggle_blend_advanced()
        _pump(app, .05)
        assert app.blend_advanced.winfo_ismapped()
        app._toggle_blend_advanced()
        assert not app.blend_advanced.winfo_ismapped()
        app._select_blend_object((keys[0], 0))
        _pump(app, .1)
        assert app.control_notebook.select() == str(app.selected_tools_tab)
        assert not app.selected_advanced_visible
        assert not app.selected_advanced_widgets[0].winfo_ismapped()

        app.attributes("-topmost", True)
        app.lift()
        _pump(app, .1)
        ImageGrab.grab(bbox=bbox).save(artifact_dir / "material-list-and-selected-inspector.png")

        # Project-level removal is driven from a real row right-click menu and
        # Delete key.  It must only alter in-memory/project state, restore as a
        # single undo, and survive a fresh project-data application/re-scan.
        browser.reset()
        browser.refresh()
        removed_key = keys[1]
        source_bytes = Path(removed_key).read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        # Windows Tk owns a modal native popup grab.  Preserve the real row
        # coordinate/right-click route while suppressing only that grab so the
        # regression runner can inspect and invoke the produced command.
        original_popup = tk.Menu.tk_popup
        tk.Menu.tk_popup = lambda *_args, **_kwargs: None
        try:
            _cell_click(app, browser.tree, "1", "source", button=3)
        finally:
            tk.Menu.tk_popup = original_popup
        remove_menu = browser.active_color_menu
        assert remove_menu is not None and "从项目移除素材" in remove_menu.entrycget(2, "label")
        browser.tree.selection_set("1")
        browser.tree.focus_set()
        browser.tree.event_generate("<Delete>")
        _pump(app, .08)
        assert removed_key not in {str(path) for path in app.files}
        assert removed_key not in app.pairs and removed_key not in app.strokes
        assert removed_key in app.removed_materials
        assert Path(removed_key).is_file() and hashlib.sha256(Path(removed_key).read_bytes()).hexdigest() == source_hash
        assert app.canvas_navigation_label.get() == "1 / 2"
        app.undo_stroke()
        assert removed_key in {str(path) for path in app.files} and removed_key not in app.removed_materials
        app.redo_stroke()
        assert removed_key not in {str(path) for path in app.files} and removed_key in app.removed_materials
        entry = tk.Entry(app.canvas_toolbar)
        entry.place(x=-500, y=-500, width=1, height=1)
        entry.focus_force()
        entry.event_generate("<Delete>")
        _pump(app, .03)
        assert len(app.files) == 2, "Delete in an Entry must not remove a material"
        entry.destroy()
        app._write_autosave()
        restored = json.loads(app.autosave_path.read_text(encoding="utf-8"))
        assert removed_key in restored["removed_materials"] and removed_key not in restored["strokes"]
        app._apply_project_data(restored)
        app.scan_inputs()
        _pump(app, .12)
        assert removed_key not in {str(path) for path in app.files}, "re-scan silently restored a removed material"

    return dict.fromkeys((
        "real_tree_color_left_and_right_click", "visible_filter_labels", "source_switch_column", "tag_persistence", "filter_or_all_search_count",
        "stable_filtered_keys", "filter_is_presentation_only", "filtered_batch_group_lock_erase_scope",
        "cross_photo_batch_undo_redo", "gesture_freezes_filtered_snapshot", "isolated_autosave_restart", "current_photo_only_roi",
        "delayed_workers_quiet", "single_selected_inspector", "visible_tk_capture",
        "bottom_toolbar_coordinates_filtered_navigation_empty_state", "bottom_toolbar_viewport_stability_continuous_fit",
        "bottom_toolbar_shortcuts_hints_entry_guard_and_distinct_icons",
        "force_refresh_f5_hint_entry_guard_single_request",
        "project_material_remove_rightclick_delete_undo_autosave_rescan_readonly",
    ), "passed")
