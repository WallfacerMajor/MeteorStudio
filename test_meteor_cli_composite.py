"""Real headless project and export checks with isolated temporary inputs."""
import json
import tempfile
import unittest
from unittest.mock import patch
import os
from pathlib import Path

import numpy as np
import tifffile

import meteor_cli_composite as cli


class CompositeCliTests(unittest.TestCase):
    def test_threshold_matches_desktop_slider_range(self):
        from meteor_composer_core import CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX
        command = cli.COMMANDS['composite.threshold']
        score_schema = command['schema']['properties']['score_cutoff']
        self.assertEqual((score_schema['minimum'], score_schema['maximum']),
                         (CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX))
        self.assertEqual((CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX), (1, 100))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            photos = root / 'photos'
            photos.mkdir()
            base, source = photos / 'base.tif', photos / 'source.tif'
            frame = np.full((32, 32, 3), 1000, np.uint16)
            for path in (base, source):
                tifffile.imwrite(path, frame, photometric='rgb')
            created = cli.create({'base': str(base), 'sources': [str(source)],
                                  'output_dir': str(root / 'projects')})
            payload = {'project_path': created['project_path'], 'source': str(source),
                       'output_dir': str(root / 'thresholds')}
            for cutoff in (0, -1, 101, True):
                with self.subTest(rejected=cutoff), self.assertRaisesRegex(ValueError, '1–100'):
                    cli.threshold({**payload, 'score_cutoff': cutoff})
            for cutoff in (1, 100):
                with self.subTest(accepted=cutoff):
                    result = cli.threshold({**payload, 'score_cutoff': cutoff})
                    self.assertEqual(result['score_cutoff'], cutoff)
                    self.assertEqual(json.loads(Path(result['project_path']).read_text(encoding='utf-8'))
                                     ['candidate_thresholds'][str(source)], cutoff)

    def test_out_of_frame_track_is_preserved_and_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            base, source = inputs / 'base.tif', inputs / 'source.tif'
            frame = np.full((64, 64, 3), 1000, np.uint16)
            for path in (base, source):
                tifffile.imwrite(path, frame, photometric='rgb')
            created = cli.create({'base': str(base), 'sources': [str(source)],
                'output_dir': str(root / 'projects'),
                'strokes': {str(source): [{'points': [[1.5, .2], [1.8, .4]],
                                          'width': 8, 'feather': 4}]}})
            self.assertEqual(cli.inspect({'project_path': created['project_path']})['strokes'], 1)
            exported = cli.export({'project_path': created['project_path'],
                'output_dir': str(root / 'exports')})
            self.assertEqual(exported['pending_out_of_frame'][0]['source'], str(source))

    def test_handoff_tracks_and_separate_same_stem_bases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, bases = root / 'sources', root / 'bases'
            inputs.mkdir()
            bases.mkdir()
            tracks = []
            sources = []
            for index in range(2):
                source = inputs / f'frame_{index}.tif'
                base = bases / f'frame_{index}.tif'
                clean = np.full((64, 64, 3), 800, np.uint16)
                bright = clean.copy()
                bright[30:34, 12:51] = 22000
                tifffile.imwrite(source, bright, photometric='rgb')
                tifffile.imwrite(base, clean, photometric='rgb')
                sources.append(source)
                tracks.append({'source_path': str(source), 'source_name': source.name,
                    'tracks': [{'start_normalized': [.2, .5], 'end_normalized': [.8, .5],
                                'score': 95}]})
            handoff = root / 'handoff.json'
            handoff.write_text(json.dumps({'format': 'meteor-screening-handoff-v1',
                'confirmed_tracks': {'format': 'meteor-confirmed-tracks-v1', 'items': tracks}}), encoding='utf-8')
            created = cli.create({'base': str(bases), 'sources': [str(item) for item in sources],
                'output_mode': 'separate', 'screening_handoff': str(handoff),
                'output_dir': str(root / 'projects')})
            details = cli.inspect({'project_path': created['project_path']})
            self.assertEqual(len(details['sources']), 2)
            self.assertEqual(details['sources'][0]['strokes'][0]['index'], 0)
            self.assertEqual(details['strokes'], 2)
            rendered = cli.export({'project_path': created['project_path'],
                'output_dir': str(root / 'exports')})
            self.assertEqual(rendered['photos'], 2)
            self.assertEqual(len([item for item in rendered['outputs'] if item.endswith('.tif')]), 2)

    def test_created_project_opens_through_tk_file_action(self):
        from meteor_composer import MeteorComposer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources, bases = root / 'sources', root / 'bases'
            sources.mkdir()
            bases.mkdir()
            other_sources = root / 'fallback-originals'
            other_sources.mkdir()
            base = np.full((96, 96, 3), 900, np.uint16)
            base_path, source_path = bases / 'base.tif', sources / 'meteor.tif'
            tifffile.imwrite(base_path, base, photometric='rgb')
            source = base.copy()
            source[45:49, 18:79] = 25000
            tifffile.imwrite(source_path, source, photometric='rgb')
            second_path = other_sources / 'meteor-other.jpg'
            from PIL import Image
            Image.fromarray((source // 257).astype(np.uint8), 'RGB').save(second_path)
            project = cli.create({'base': str(base_path),
                'sources': [str(source_path), str(second_path)],
                'strokes': {str(source_path): [{'points': [[.2, .5], [.8, .5]],
                                               'width': 8, 'feather': 4}],
                            str(second_path): []},
                'output_dir': str(root / 'projects')})['project_path']
            with patch.dict(os.environ, {'APPDATA': str(root / 'appdata'),
                                      'LOCALAPPDATA': str(root / 'local')}), \
                 patch.object(MeteorComposer, '_restore_autosave'), \
                 patch.object(MeteorComposer, '_setup_autosave'):
                app = MeteorComposer()
                app.autosave_path = root / 'isolated-autosave.json'
                app.autosave_suspended = True
                try:
                    app.show_composite_workspace()
                    app.geometry('1100x800+20+20')
                    app.deiconify()
                    app.attributes('-topmost', True)
                    app.lift()
                    app.update()
                    button = app.load_project_button
                    with patch('meteor_composer.filedialog.askopenfilename', return_value=project):
                        x, y = button.winfo_width() // 2, button.winfo_height() // 2
                        self.assertIs(button.winfo_containing(button.winfo_rootx() + x,
                                                               button.winfo_rooty() + y), button)
                        button.event_generate('<ButtonPress-1>', x=x, y=y)
                        button.event_generate('<ButtonRelease-1>', x=x, y=y)
                        app.update()
                    self.assertEqual(Path(app.active_project_path), Path(project))
                    self.assertEqual(len(app.strokes[str(source_path)]), 1)
                    self.assertIn(second_path, app.files)
                    status, run_dir, count, *_ = app._export_worker(
                        root / 'desktop-export', {source_path: app.strokes[str(source_path)]},
                        {str(source_path): base_path}, {}, app.adjustment_defaults,
                        True, False, '滤色', {str(source_path): source_path}, 'combined')
                    self.assertEqual((status, count), ('exported', 1))
                    self.assertTrue((run_dir / 'processing_report.json').is_file())
                    command_export = cli.export({'project_path': project,
                        'output_dir': str(root / 'cli-export')})
                    gui_tiff = next((run_dir / 'final_tiff').glob('*.tif'))
                    cli_tiff = next(Path(item) for item in command_export['outputs']
                                    if item.endswith('.tif'))
                    np.testing.assert_array_equal(tifffile.imread(gui_tiff), tifffile.imread(cli_tiff))
                    self.assertFalse(app.autosave_path.exists())
                finally:
                    app.attributes('-topmost', False)
                    app.destroy()

    def test_project_edit_preview_export_multi_photo(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, bases = root / 'sources', root / 'bases'
            inputs.mkdir()
            bases.mkdir()
            base_path = bases / 'clean.tif'
            base = np.full((96, 96, 3), 1000, np.uint16)
            tifffile.imwrite(base_path, base, photometric='rgb')
            base_before = base_path.read_bytes()
            sources, strokes, before = [], {}, {}
            for index, y in enumerate((35, 62)):
                source = base.copy()
                source[y-2:y+3, 17:80] = 30000
                path = inputs / f'meteor_{index}.tif'
                tifffile.imwrite(path, source, photometric='rgb')
                sources.append(path)
                before[str(path)] = path.read_bytes()
                strokes[str(path)] = [{'points': [[17/95, y/95], [79/95, y/95]],
                                       'width': 8, 'feather': 4}]
            created = cli.create({'base': str(base_path), 'sources': [str(item) for item in sources],
                'strokes': strokes, 'output_dir': str(root / 'projects')})
            project = Path(created['project_path'])
            self.assertEqual(cli.inspect({'project_path': str(project)})['strokes'], 2)
            edited = cli.edit({'project_path': str(project), 'source': str(sources[0]),
                'index': 0, 'action': 'set', 'changes': {'brightness_override': 110,
                    'offset_x': .02, 'source_mode': 'original'},
                'output_dir': str(root / 'projects')})
            edited_project = Path(edited['project_path'])
            self.assertEqual(json.loads(project.read_text(encoding='utf-8'))['strokes'][str(sources[0])][0]['offset_x'], 0)
            self.assertEqual(json.loads(edited_project.read_text(encoding='utf-8'))['strokes'][str(sources[0])][0]['offset_x'], .02)
            detected = cli.detect({'project_path': str(edited_project),
                'source': str(sources[0]), 'output_dir': str(root / 'projects')})
            self.assertTrue(Path(detected['project_path']).is_file())
            self.assertEqual(cli.inspect({'project_path': detected['project_path']})['strokes'], 2)
            candidate_project = json.loads(edited_project.read_text(encoding='utf-8'))
            candidate = dict(candidate_project['strokes'][str(sources[0])][0])
            candidate['points'] = [[.22, .38], [.76, .38]]
            candidate['auto_score'] = 74
            candidate['locked'] = False
            candidate_project['candidates'] = {str(sources[0]): [candidate]}
            candidate_path = root / 'candidate_project.json'
            candidate_path.write_text(json.dumps(candidate_project), encoding='utf-8')
            locked = cli.edit({'project_path': str(candidate_path), 'source': str(sources[0]),
                'index': 0, 'action': 'lock_candidate', 'output_dir': str(root / 'projects')})
            self.assertTrue(json.loads(Path(locked['project_path']).read_text(encoding='utf-8'))['strokes'][str(sources[0])][-1]['locked'])
            with self.assertRaises(ValueError):
                cli.edit({'project_path': str(edited_project), 'source': str(sources[0]),
                    'index': 0, 'action': 'set', 'changes': {'opacity': 2},
                    'output_dir': str(root / 'projects')})
            optimized = cli.optimize({'project_path': str(edited_project),
                'source': str(sources[0]), 'index': 0, 'output_dir': str(root / 'projects')})
            optimized_mark = json.loads(Path(optimized['project_path']).read_text(encoding='utf-8'))['strokes'][str(sources[0])][0]
            self.assertIsNotNone(optimized_mark['auto_black_point'])
            preview = cli.preview({'project_path': str(edited_project), 'output_dir': str(root / 'previews')})
            self.assertEqual(preview['photos'], 2)
            self.assertTrue(any('来源标注' in item for item in preview['outputs']))
            exported = cli.export({'project_path': str(edited_project), 'output_dir': str(root / 'exports')})
            self.assertEqual(exported['photos'], 2)
            final = next(Path(item) for item in exported['outputs'] if item.endswith('.tif'))
            rendered = tifffile.imread(final)
            self.assertEqual(rendered.dtype, np.uint16)
            self.assertGreater(int(rendered.max()), int(base.max()))
            feedback = cli.feedback({'project_path': str(edited_project),
                'output_dir': str(root / 'feedback')})
            self.assertTrue(Path(feedback['result_path']).is_file())
            self.assertEqual(feedback['explicit_screening_samples'], 0)
            self.assertFalse(feedback['eligible_for_training'])
            with self.assertRaises(ValueError):
                cli.learn({'project_path': str(edited_project),
                    'output_dir': str(root / 'feedback')})
            self.assertEqual(base_path.read_bytes(), base_before)
            self.assertEqual({str(item): item.read_bytes() for item in sources}, before)


if __name__ == '__main__':
    unittest.main()
