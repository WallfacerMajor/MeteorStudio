"""Isolated Tk visual and navigation check for the shared launcher/theme."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PIL import ImageGrab


def pump(root, seconds=.15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        root.update()
        time.sleep(.01)


def run():
    from meteor_composer import MeteorComposer
    output = Path('review-artifacts/rework-visual-01')
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(prefix='meteor-visual-') as temporary:
        with patch.dict(os.environ, {'APPDATA': str(Path(temporary) / 'appdata'),
                                     'LOCALAPPDATA': str(Path(temporary) / 'local')}), \
             patch.object(MeteorComposer, '_restore_autosave'), \
             patch.object(MeteorComposer, '_setup_autosave'):
            app = MeteorComposer()
            app.autosave_path = Path(temporary) / 'autosave.json'
            app.autosave_suspended = True
            try:
                for width in (1280, 990):
                    app.show_toolbox()
                    app.geometry(f'{width}x{820 if width == 1280 else 750}+20+20')
                    app.attributes('-topmost', True)
                    pump(app, .4)
                    home = app.toolbox_home
                    assert len(home.tool_buttons) == 12
                    assert all(button.winfo_ismapped() for button in home.tool_buttons.values())
                    if width == 1280:
                        control = home.tool_buttons['control_points']
                        assert control.winfo_rooty() + control.winfo_height() <= app.winfo_rooty() + app.winfo_height(), 'control point clipped'
                    for key in ('screening', 'alignment', 'composite', 'video', 'video_intervals') if width == 1280 else ():
                        button = home.tool_buttons[key]
                        x = button.winfo_rootx() + button.winfo_width() // 2
                        y = button.winfo_rooty() + button.winfo_height() // 2
                        assert button.winfo_containing(x, y) is button, key
                    if width == 1280:
                        calls = []
                        with patch.object(app, 'navigate_tool', side_effect=lambda spec, _path: calls.append(spec.key)):
                            for key in home.tool_buttons:
                                button = home.tool_buttons[key]
                                row = button.master
                                before = len(calls)
                                row.event_generate('<ButtonPress-1>', x=1, y=1)
                                row.event_generate('<ButtonRelease-1>', x=1, y=1)
                                pump(app, .02)
                                assert calls[before:] == [key], (key, 'row edge', calls[before:])
                                for widget in button.master.winfo_children():
                                    x = widget.winfo_width() // 2
                                    y = widget.winfo_height() // 2
                                    assert widget.winfo_containing(widget.winfo_rootx() + x,
                                                                   widget.winfo_rooty() + y) is widget
                                    before = len(calls)
                                    widget.event_generate('<ButtonPress-1>', x=x, y=y)
                                    widget.event_generate('<ButtonRelease-1>', x=x, y=y)
                                    pump(app, .02)
                                    assert calls[before:] == [key], (key, widget, calls[before:])
                            button = home.tool_buttons['alignment']
                            button.focus_force()
                            pump(app, .05)
                            assert app.focus_get() is button
                            button.event_generate('<KeyPress-space>')
                            button.event_generate('<KeyRelease-space>')
                            pump(app, .03)
                            assert calls[-1] == 'alignment', calls
                            assert button.master.cget('highlightbackground') == '#8fb3ce'
                        result['row_pointer_keyboard'] = 'passed'
                    bounds = (app.winfo_rootx(), app.winfo_rooty(),
                              app.winfo_rootx() + app.winfo_width(),
                              app.winfo_rooty() + app.winfo_height())
                    ImageGrab.grab(bbox=bounds).save(output / f'home-v4c-{width}.png')
                    result[str(width)] = {'size': [app.winfo_width(), app.winfo_height()],
                                          'requested': [app.winfo_reqwidth(), home.winfo_reqwidth()],
                                          'minimum': list(app.minsize()),
                                          'buttons': len(home.tool_buttons)}
                    app.attributes('-topmost', False)
            finally:
                app.destroy()
    return result


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
