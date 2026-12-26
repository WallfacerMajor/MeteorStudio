"""Real Tk regression for shared action hints and composite workspace geometry."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PIL import ImageGrab
import numpy as np
import tifffile


def pump(app, seconds=0.12):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        app.update()
        time.sleep(0.01)


def click(app, widget):
    app.lift()
    pump(app, .05)
    x, y = max(2, widget.winfo_width() // 2), max(2, widget.winfo_height() // 2)
    rootx, rooty = widget.winfo_rootx() + x, widget.winfo_rooty() + y
    assert widget.winfo_containing(rootx, rooty) is widget, (widget, "obscured", widget.winfo_ismapped(), widget.winfo_rootx(), widget.winfo_rooty(), widget.winfo_width(), widget.winfo_height(), widget.winfo_containing(rootx, rooty))
    widget.event_generate("<ButtonPress-1>", x=x, y=y, rootx=rootx, rooty=rooty)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y, rootx=rootx, rooty=rooty)
    pump(app)


def click_tab(app, index):
    book = app.control_notebook
    target = None
    for y in range(3, 55, 3):
        for x in range(3, book.winfo_width() - 2, 3):
            try:
                if book.index(f"@{x},{y}") == index:
                    target = (x, y)
                    break
            except Exception:
                continue
        if target:
            break
    assert target is not None, (index, book.winfo_width(), book.winfo_height())
    book.event_generate("<ButtonPress-1>", x=target[0], y=target[1])
    book.event_generate("<ButtonRelease-1>", x=target[0], y=target[1])
    pump(app)
    assert book.index(book.select()) == index, (index, book.index(book.select()), book.bbox(index), book.winfo_width(), book.winfo_ismapped(), app.edit_inspector.winfo_ismapped())


def viewport(app):
    return (app.canvas.winfo_width(), app.canvas.winfo_height(),
            app.display_box, app.canvas_center_x, app.canvas_center_y)


def run_smoke():
    from meteor_composer import MeteorComposer

    output = Path("review-artifacts/composite-ux-20261011")
    output.mkdir(parents=True, exist_ok=True)
    report = {"screenshots": []}
    with tempfile.TemporaryDirectory() as temporary:
        with patch.dict(os.environ, {"APPDATA": str(Path(temporary) / "appdata")}), \
             patch.object(MeteorComposer, "_restore_autosave"), \
             patch.object(MeteorComposer, "_setup_autosave"):
            app = MeteorComposer()
        try:
            app.attributes("-topmost", True)
            app.lift()
            app.autosave_path = Path(temporary) / "autosave.json"
            app.active_project_path = None
            app.autosave_suspended = True
            app._refresh_project_context()
            app.show_composite_workspace()
            base_dir = Path(temporary) / "base"
            source_dir = Path(temporary) / "source"
            base_dir.mkdir()
            source_dir.mkdir()
            base = np.zeros((480, 720, 3), dtype=np.uint16)
            base[:, :, 0] = 2000
            base[:, :, 1] = 2600
            base[:, :, 2] = 4400
            for x, y in ((80, 70), (280, 150), (530, 120), (620, 320), (140, 370)):
                base[y-2:y+3, x-2:x+3] = (42000, 47000, 55000)
            source = base.copy()
            for x in range(180, 520):
                y = 400 - (x - 180) // 3
                source[y-2:y+3, x-2:x+3] = (52000, 58000, 63000)
            tifffile.imwrite(base_dir / "sky.tif", base)
            tifffile.imwrite(source_dir / "sky.tif", source)
            app.source_dir.set(str(source_dir))
            app.base_dir.set(str(base_dir / "sky.tif"))
            assert app.scan_inputs()
            app._set_view_mode("source")
            pump(app, 1.7)
            app.composite_workflow.refresh()
            for width in (1000, 1280, 1600):
                app.geometry(f"{width}x820+20+20")
                pump(app, 1.7)
                width_actual = app.composite_panel.winfo_width()
                canvas_width = app.canvas.winfo_width()
                ratio = round(canvas_width / width_actual, 3)
                assert ratio >= .45, (width, ratio, canvas_width, width_actual)
                assert app.canvas_toolbar.winfo_ismapped(), (width, "canvas toolbar hidden")
                screenshot = output / f"composite-{width}.png"
                ImageGrab.grab(bbox=(app.winfo_rootx(), app.winfo_rooty(),
                                    app.winfo_rootx() + app.winfo_width(),
                                    app.winfo_rooty() + app.winfo_height())).save(screenshot)
                report[str(width)] = {"canvas_ratio": ratio, "canvas_width": canvas_width,
                                      "material_width": app.material_panel.winfo_width() if app.material_panel_visible else 0,
                                      "inspector_width": app.edit_inspector.winfo_width()}
                report["screenshots"].append(str(screenshot))

            app.geometry("1000x820+20+20")
            pump(app, .25)
            app._set_paths_panel_visible(True)
            pump(app, .1)
            entry = next(widget for widget in app.paths_panel.grid_slaves(row=1, column=1)
                         if widget.winfo_class() == "TEntry")
            entry.focus_force()
            pump(app, .05)
            assert app.focus_get() is entry
            app._set_paths_panel_visible(False)
            pump(app, 1.7)

            before = viewport(app)
            click_tab(app, 1)
            app.blend_tools_tab._inspector_canvas.yview_moveto(1)
            pump(app, .1)
            click(app, app.blend_more_button)
            click_tab(app, 2)
            pump(app, 1.7)
            assert viewport(app) == before, ("tab or more changed canvas", before, viewport(app))
            assert app.focus_get() is not None

            button = app.export_button
            assert button.instate(["disabled"])
            assert button._disabled_reason
            button.event_generate("<Enter>")
            pump(app, .55)
            hint = button._action_hint
            assert hint.popup is not None
            hint_label = hint.popup.winfo_children()[0]
            assert button._disabled_reason in hint_label.cget("text")
            invoked = []
            button.configure(command=lambda: invoked.append(True))
            click(app, button)
            assert not invoked
            hint.hide()

            click(app, app.material_toggle_button)
            assert app.material_panel_visible
            click(app, app.material_toggle_button)
            assert not app.material_panel_visible
            click(app, app.inspector_toggle_button)
            assert not app.inspector_panel_visible
            click(app, app.inspector_toggle_button)
            assert app.inspector_panel_visible
            assert "恢复记录" in app.project_context.get()
            assert str(app.autosave_path) in app.project_context_label._action_hint_text
            report["scope"] = "empty project; real Tk geometry, entry focus, tabs, more, hints and sidebars"
        finally:
            app.destroy()
    return report


if __name__ == "__main__":
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))
