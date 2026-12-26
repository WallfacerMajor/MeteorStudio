"""Capture representative nonmeteor workspaces with an isolated profile."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PIL import ImageGrab


def pump(root, seconds=.2):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        root.update()
        time.sleep(.01)


def run():
    from meteor_composer import MeteorComposer
    from control_points_workspace import ControlPointsWindow
    from white_balance_workspace import WhiteBalanceWindow
    from light_pollution_workspace import LightPollutionWindow
    from laboratory_workspace import LaboratoryWindow

    output = Path('review-artifacts/rework-visual-01')
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory(prefix='meteor-visual-windows-') as temporary:
        with patch.dict(os.environ, {'APPDATA': str(Path(temporary) / 'appdata'),
                                     'LOCALAPPDATA': str(Path(temporary) / 'local')}), \
             patch.object(MeteorComposer, '_restore_autosave'), \
             patch.object(MeteorComposer, '_setup_autosave'):
            app = MeteorComposer()
            app.autosave_path = Path(temporary) / 'autosave.json'
            app.autosave_suspended = True
            app.withdraw()
            try:
                for name, build in (
                    ('control-points', lambda: ControlPointsWindow(app)),
                    ('white-balance', lambda: WhiteBalanceWindow(app)),
                    ('light-pollution', lambda: LightPollutionWindow(app)),
                    ('laboratory', lambda: LaboratoryWindow(app, 'trails')),
                ):
                    window = build()
                    try:
                        window.geometry('1100x760+25+25')
                        window.attributes('-topmost', True)
                        pump(app, .35)
                        box = (window.winfo_rootx(), window.winfo_rooty(),
                               window.winfo_rootx() + window.winfo_width(),
                               window.winfo_rooty() + window.winfo_height())
                        ImageGrab.grab(bbox=box).save(output / f'{name}-v2-1100.png')
                        report[name] = [window.winfo_width(), window.winfo_height()]
                    finally:
                        window.destroy()
                        pump(app, .05)
            finally:
                app.destroy()
    return report


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
