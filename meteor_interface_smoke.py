"""Isolated real-Tk geometry and pointer check for meteor workspace layout."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PIL import ImageGrab


def pump(root, seconds=.15):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        root.update()
        time.sleep(.01)


def hit(root, widget):
    x = widget.winfo_rootx() + widget.winfo_width() // 2
    y = widget.winfo_rooty() + widget.winfo_height() // 2
    assert widget.winfo_containing(x, y) is widget, (widget, x, y)
    widget.event_generate('<ButtonPress-1>', x=widget.winfo_width() // 2,
                          y=widget.winfo_height() // 2)
    widget.event_generate('<ButtonRelease-1>', x=widget.winfo_width() // 2,
                          y=widget.winfo_height() // 2)
    pump(root)


def capture(root, window, path):
    window.attributes('-topmost', True)
    window.lift()
    pump(root, .1)
    box = (window.winfo_rootx(), window.winfo_rooty(),
           window.winfo_rootx() + window.winfo_width(),
           window.winfo_rooty() + window.winfo_height())
    ImageGrab.grab(bbox=box).save(path)
    window.attributes('-topmost', False)


def run():
    from meteor_composer import MeteorComposer
    from meteor_screening import MeteorScreeningWindow
    from alignment_workspace import AlignmentWorkspace

    output = Path('review-artifacts/meteor-interface')
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory(prefix='meteor-interface-') as temporary:
        with patch.dict(os.environ, {'APPDATA': str(Path(temporary) / 'appdata')}), \
             patch.object(MeteorComposer, '_restore_autosave'), \
             patch.object(MeteorComposer, '_setup_autosave'):
            app = MeteorComposer()
            app.autosave_path = Path(temporary) / 'composite-autosave.json'
            app.autosave_suspended = True
            try:
                app.geometry('1280x820+30+30')
                app.show_toolbox()
                pump(app, .4)
                assert all(button.winfo_ismapped() for button in app.toolbox_home.tool_buttons.values())
                capture(app, app, output / 'home-1280.png')
                report['home_buttons'] = len(app.toolbox_home.tool_buttons)
                app.show_composite_workspace()
                pump(app, .3)
                assert app.paths_panel.winfo_height() < 220, app.paths_panel.winfo_height()
                capture(app, app, output / 'composite-setup-1280.png')
                report['composite_setup_height'] = app.paths_panel.winfo_height()

                screening = MeteorScreeningWindow(app)
                screening.autosave_path = Path(temporary) / 'screening-autosave.json'
                screening.lift()
                for width in (1280, 980):
                    screening.geometry(f'{width}x720+30+30')
                    pump(app, .3)
                    assert screening.canvas.winfo_width() >= width * .27, screening.canvas.winfo_width()
                    hit(app, screening.filter_name_entry)
                    capture(app, screening, output / f'screening-{width}.png')
                    report[f'screening_{width}'] = screening.canvas.winfo_width()
                screening.destroy()

                alignment = AlignmentWorkspace(app, on_ready=lambda *_args: None)
                alignment.geometry('1000x720+30+30')
                pump(app, .4)
                assert not hasattr(alignment.inputs_tab, '_inspector_canvas')
                assert alignment.reference_focal_input.winfo_ismapped()
                capture(app, alignment, output / 'alignment-1000.png')
                report['alignment_inspector'] = alignment.edit_inspector.winfo_width()
                report['alignment_tab_height'] = alignment.inputs_tab.winfo_height()
                report['alignment_required_height'] = alignment.inputs_tab.winfo_reqheight()
                alignment.destroy()
            finally:
                app.destroy()
    return report


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
