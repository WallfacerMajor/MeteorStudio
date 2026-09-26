"""Real Tk navigation and real Siril/PTGui, isolated multi-photo fixtures."""
import hashlib
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image, ImageGrab
from toolbox_smoke import click, pump, widgets


def run(app):
    from toolbox import SoftwareRegistry
    software = {key: SoftwareRegistry().resolve(key) for key in ('siril', 'ptgui')}
    assert all(software.values()), software
    with tempfile.TemporaryDirectory(prefix='control-points-smoke-') as temp:
        root = Path(temp)
        app.autosave_path = root/'autosave.json'
        source = root/'photos'
        source.mkdir()
        rng = np.random.default_rng(412)
        plane = rng.normal(12, 1, (900, 1200)).astype(np.float32)
        yy, xx = np.mgrid[-15:16, -15:16]
        for _ in range(220):
            x, y = int(rng.integers(40, 1160)), int(rng.integers(40, 860))
            sigma = rng.uniform(3, 5)
            plane[y-15:y+16, x-15:x+16] += rng.uniform(80, 190)*np.exp(-(xx*xx+yy*yy)/(2*sigma*sigma))
        plane = np.clip(plane, 0, 255).astype(np.uint8)
        paths = []
        for i, shift in enumerate((0, 9, 18)):
            path = source/f'photo{i}.png'
            moved = cv2.warpAffine(plane, np.float32([[1, 0, shift], [0, 1, 3*i]]), (1200, 900), borderValue=12)
            Image.fromarray(moved).convert('RGB').save(path)
            paths.append(path)
        hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        app.show_toolbox()
        click(app, app.toolbox_home.tool_buttons['control_points'])
        window = app.control_points_window
        assert app.state()=='withdrawn' and not hasattr(window, 'base_path')
        assert window.mode.get()=='有序优先＋全局补配'
        assert window.start.instate(['disabled'])
        assert not window.remove_existing_check.winfo_ismapped()
        with patch('control_points_workspace.filedialog.askopenfilenames', return_value=list(map(str, paths))):
            click(app, window.add)
        assert len(window.tree.get_children())==3
        assert window.start.instate(['!disabled'])
        window.output.set(str(root/'output'))
        errors = []
        def wait_done():
            deadline = time.monotonic()+120
            while window.busy:
                pump(app, .05)
                assert time.monotonic()<deadline, window.status.get()
            pump(app, 1.4)
            assert not errors, errors
        with patch('toolbox.require_software', return_value=software), patch('error_dialog.show_copyable_error', side_effect=lambda *a, **k: errors.append((a, k))):
            click(app, window.start)
            assert window.busy and window.add.instate(['disabled'])
            wait_done()
            assert window.result and window.result.is_file(), window.status.get()
            data = json.loads(window.result.read_text(encoding='utf-8'))
            project = data['project']
            assert len(project['imagegroups'])==3
            points = project['controlpoints']
            assert len(points)>=24
            assert {cp['0'][0] for cp in points}|{cp['1'][0] for cp in points}=={0, 1, 2}
            assert all(type(v) is int for cp in points for side in ('0', '1') for v in cp[side][2:])
            report = json.loads((window.result.parent/'report.json').read_text(encoding='utf-8'))
            assert report['matching_mode']=='adjacent' and report['connected_images']==3
            assert report['inputs_unchanged'] and not report['needs_review']
            first = window.result
            initial_hash = hashlib.sha256(first.read_bytes()).hexdigest()
            with patch('control_points_workspace.filedialog.askopenfilename', return_value=str(first)):
                click(app, window.load)
            assert window.project_path==first and window.add.instate(['disabled'])
            assert window.remove_existing_check.winfo_ismapped()
            assert not window.remove_existing_points.get()
            click(app, window.start)
            wait_done()
            updated = json.loads(window.result.read_text(encoding='utf-8'))['project']
            assert updated['controlpoints']==points
            assert hashlib.sha256(first.read_bytes()).hexdigest()==initial_hash
            # A non-stellar old point proves clearing rather than merely adding
            # duplicates. Keep the source PTS and its other settings intact.
            old_data = json.loads(first.read_text(encoding='utf-8'))
            marker = {'t': 1, '0': [0, 0, 9, 11], '1': [0, 0, 19, 21]}
            old_data['project']['controlpoints'].append(marker)
            existing = first.parent/'existing.pts'
            existing.write_text(json.dumps(old_data), encoding='utf-8')
            original_pts = existing.read_bytes()
            with patch('control_points_workspace.filedialog.askopenfilename', return_value=str(existing)):
                click(app, window.load)
            click(app, window.remove_existing_check)
            assert window.remove_existing_points.get()
            click(app, window.start)
            assert window.remove_existing_check.instate(['disabled'])
            wait_done()
            replaced = json.loads(window.result.read_text(encoding='utf-8'))['project']
            assert marker not in replaced['controlpoints'] and len(replaced['controlpoints'])>=24
            assert replaced['imagegroups']==old_data['project']['imagegroups']
            if 'panoramaparams' in old_data['project']:
                assert replaced['panoramaparams']==old_data['project']['panoramaparams']
            assert existing.read_bytes()==original_pts
            replacement_report = json.loads((window.result.parent/'report.json').read_text(encoding='utf-8'))
            assert replacement_report['removed_existing_points']==len(points)+1
            assert replacement_report['remove_existing_points']
        assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p, h in hashes.items())
        assert window.combo.winfo_rootx()>window.tree.winfo_rootx()+window.tree.winfo_width()
        artifact = Path('review-artifacts/multi-photo-control-points')
        artifact.mkdir(parents=True, exist_ok=True)
        window.update()
        ImageGrab.grab(bbox=(window.winfo_rootx(), window.winfo_rooty(),
                            window.winfo_rootx()+window.winfo_width(),
                            window.winfo_rooty()+window.winfo_height())).save(artifact/'workspace.png')
        back = next(w for w in widgets(window) if getattr(w, '_action_hint_text', '')=='← 工具箱' or (hasattr(w, 'cget') and w.winfo_class()=='TButton' and w.cget('text')=='← 工具箱'))
        click(app, back)
        pump(app, 1.4)
        assert app.control_points_window is None and app.toolbox_home.winfo_ismapped()
        click(app, app.toolbox_home.tool_buttons['alignment'])
        assert app.alignment_window and hasattr(app.alignment_window, 'base_path')
        app.alignment_window._request_close()
        pump(app, 1.4)
        result = dict.fromkeys(('home_entry_no_reference', 'real_photo_picker', 'real_siril_detection',
                             'one_project_three_photos', 'ordered_global_schedule', 'existing_points_preserved',
                             'remove_existing_checkbox_and_regenerate', 'pts_and_lens_projection_readonly',
                             'all_inputs_readonly', 'right_inspector', 'delayed_navigation_cleanup',
                             'meteor_alignment_remains_separate'), 'passed')
        result['generated_control_points'] = len(points)
        return result


if __name__=='__main__':
    from meteor_composer import MeteorComposer
    with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
        app = MeteorComposer()
    try:
        print(json.dumps(run(app), ensure_ascii=False))
    finally:
        app.destroy()
