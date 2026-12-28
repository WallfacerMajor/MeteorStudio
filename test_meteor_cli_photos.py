"""Focused headless checks; all writes live under temporary output roots."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import meteor_cli_photos as photos


class PhotoCliTests(unittest.TestCase):
    def test_registry_and_discovery(self):
        self.assertEqual(set(photos.COMMANDS), {
            'photo.scan', 'photo.screen', 'photo.select', 'photo.export_selected', 'photo.align',
            'photo.control_points', 'photo.compose'})
        self.assertTrue(all(entry['schema']['additionalProperties'] is False
                            and callable(entry['run']) for entry in photos.COMMANDS.values()))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'photos'
            folder.mkdir()
            for name in ('DSC1.ARW', 'DSC1.JPG', 'DSC2.JPG', 'DSC3.TIF'):
                (folder / name).touch()
            result = photos.scan({'source_dir': str(folder)})
            self.assertEqual(result['count'], 3)
            paired = next(item for item in result['sources'] if item['path'].endswith('DSC1.ARW'))
            self.assertTrue(paired['proxy_path'].endswith('DSC1.JPG'))

    def test_select_preserves_explicit_candidate_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            source = inputs / 'a.tif'
            source.touch()
            candidate = {'start': [1, 1], 'end': [20, 3], 'score': 80}
            result_file = root / 'result.json'
            result_file.write_text(json.dumps({'format': 'meteor-cli-candidate-probe-v1',
                'results': [{'path': str(source), 'candidates': [candidate], 'score': 80,
                             'analysis_width': 32, 'analysis_height': 32}]}), encoding='utf-8')
            selected = photos.select({'result_path': str(result_file), 'output_dir': str(root / 'out'),
                'decisions': {str(source): 'accept'},
                'candidate_labels': {str(source): {'0': 'meteor'}}})
            handoff = json.loads(Path(selected['result_path']).read_text(encoding='utf-8'))
            self.assertEqual(handoff['format'], 'meteor-screening-handoff-v1')
            self.assertEqual(handoff['reviews'][str(source)]['candidates'][0]['label'], 'meteor')
            self.assertEqual(handoff['source_paths'], [str(source)])
            rejected = photos.select({'result_path': str(result_file), 'output_dir': str(root / 'out'),
                'candidate_labels': {str(source): {'0': 'not_meteor'}}})
            rejected_handoff = json.loads(Path(rejected['result_path']).read_text(encoding='utf-8'))
            self.assertEqual(rejected_handoff['source_paths'], [])

    def test_compose_writes_16bit_and_keeps_inputs_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            base_file, source_file = inputs / 'base.tif', inputs / 'meteor.tif'
            base = np.full((80, 80, 3), 1000, np.uint16)
            source = base.copy()
            source[37:42, 15:66] = 28000
            tifffile.imwrite(base_file, base, photometric='rgb')
            tifffile.imwrite(source_file, source, photometric='rgb')
            before = (base_file.read_bytes(), source_file.read_bytes())
            result = photos.compose({'base': str(base_file), 'source': str(source_file),
                'output_dir': str(root / 'out'),
                'strokes': [{'points': [[.2, .5], [.8, .5]], 'width': 9, 'feather': 4}]})
            rendered = tifffile.imread(result['result_path'])
            self.assertEqual(rendered.dtype, np.uint16)
            self.assertGreater(int(rendered.max()), int(base.max()))
            self.assertEqual((base_file.read_bytes(), source_file.read_bytes()), before)
            handoff = root / 'handoff.json'
            handoff.write_text(json.dumps({'format': 'meteor-screening-handoff-v1',
                'confirmed_tracks': {'format': 'meteor-confirmed-tracks-v1',
                'items': [{'source_path': str(source_file), 'source_name': source_file.name,
                           'tracks': [{'start_normalized': [.2, .5],
                                       'end_normalized': [.8, .5], 'score': 90}]}]}}), encoding='utf-8')
            from_handoff = photos.compose({'base': str(base_file), 'source': str(source_file),
                'output_dir': str(root / 'out'), 'screening_handoff': str(handoff)})
            self.assertGreater(int(tifffile.imread(from_handoff['result_path']).max()), int(base.max()))

    def test_screen_empty_sky_mask_probes_valid_image_without_tk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            for index in range(3):
                tifffile.imwrite(inputs / f'{index}.tif',
                    np.full((80, 80, 3), 100 + index, np.uint8), photometric='rgb')
            regions = []
            def detector(_current, _reference, **kwargs):
                regions.append(kwargs['valid_region'].copy())
                return [], 0
            with patch('pretrained_detection.detection_sky_mask',
                       side_effect=lambda current: np.zeros(current.shape[:2], np.uint8)), \
                 patch('meteor_composer_core.detect_trails', side_effect=detector):
                result = photos.screen({'source_dir': str(inputs),
                    'output_dir': str(root / 'out')})
            self.assertEqual(result['photos'], 3)
            self.assertEqual(len(regions), 3)
            self.assertTrue(all(np.all(region == 255) for region in regions))
            self.assertEqual(result['capability'], 'temporal_model_candidate_probe')
            rows = json.loads(Path(result['result_path']).read_text(encoding='utf-8'))['results']
            self.assertTrue(all('有效整图（未限定天空）' in row['note'] for row in rows))

    def test_select_rejects_unknown_candidate_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'a.tif'
            source.touch()
            result_file = root / 'result.json'
            result_file.write_text(json.dumps({'format': 'meteor-cli-candidate-probe-v1',
                'results': [{'path': str(source), 'candidates': [], 'score': 0}]}), encoding='utf-8')
            with self.assertRaises(ValueError):
                photos.select({'result_path': str(result_file), 'output_dir': str(root / 'out'),
                    'candidate_labels': {str(root / 'unknown.tif'): {'0': 'meteor'}}})

    def test_real_small_photo_chain(self):
        """The screening detector is real; the explicit compose stroke is user input."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            files = []
            for index in range(3):
                frame = np.full((240, 240, 3), 700, np.uint16)
                frame[18:210:17, 20:225:17] = 3200
                if index == 1:
                    for x in range(38, 199):
                        frame[70 + x // 4 - 9:73 + x // 4 - 9, x] = 32000
                path = inputs / f'frame_{index:02d}.tif'
                tifffile.imwrite(path, frame, photometric='rgb')
                files.append(path)
            discovered = photos.scan({'source_dir': str(inputs)})
            self.assertEqual(discovered['count'], 3)
            screened = photos.screen({'source_dir': str(inputs), 'output_dir': str(root / 'out')})
            self.assertEqual(screened['photos'], 3)
            self.assertTrue(Path(screened['result_path']).is_file())
            selected = photos.select({'result_path': screened['result_path'],
                'output_dir': str(root / 'out'), 'decisions': {str(files[1]): 'accept'}})
            self.assertTrue(Path(selected['result_path']).is_file())
            composed = photos.compose({'base': str(files[0]), 'source': str(files[1]),
                'output_dir': str(root / 'out'),
                'strokes': [{'points': [[38 / 239, 70 / 239], [198 / 239, 110 / 239]],
                             'width': 8, 'feather': 4}], 'blend_mode': 'screen'})
            result = tifffile.imread(composed['result_path'])
            self.assertEqual(result.dtype, np.uint16)
            self.assertGreater(int(result.max()), 700)

    def test_external_services_receive_paths_without_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'photos'
            inputs.mkdir()
            base, meteor, siril, ptgui = (inputs / name for name in ('base.tif', 'm.tif', 'siril.exe', 'ptgui.exe'))
            for path in (base, meteor, siril, ptgui):
                path.touch()
            from ptgui_pipeline import AlignmentResult
            expected = AlignmentResult(str(root / 'out' / 'task'), str(root / 'out' / 'task' / 'project.pts'),
                None, None, [], '', '', str(ptgui), str(siril))
            handoff = inputs / 'handoff.json'
            handoff.write_text(json.dumps({'format': 'meteor-screening-handoff-v1',
                'reviews': {}, 'confirmed_tracks': {'format': 'meteor-confirmed-tracks-v1',
                'items': [{'source_path': str(meteor), 'source_name': meteor.name,
                           'tracks': [{'start_normalized': [.1, .2], 'end_normalized': [.8, .4]}]}]}}), encoding='utf-8')
            with patch('ptgui_pipeline.run_alignment_pipeline', return_value=expected) as align:
                result = photos.align({'reference': str(base), 'meteor_files': [str(meteor)],
                    'output_dir': str(root / 'out'), 'siril': str(siril), 'ptgui': str(ptgui),
                    'focal_length': 20, 'screening_handoff': str(handoff)})
            self.assertEqual(Path(result['result_path']), Path(expected.project_file))
            self.assertEqual(align.call_args.args[:2], (base, [meteor]))
            self.assertEqual(align.call_args.kwargs['confirmed_tracks_by_file'][meteor.name.casefold()][0]['start_normalized'], [.1, .2])
            with patch('starpoint_bridge.bridge.run', return_value=(root / 'out' / 'StarPoints.pts', {'added_points': 2})) as bridge:
                result = photos.control_points({'images': [str(base), str(meteor)],
                    'output_dir': str(root / 'out'), 'siril': str(siril), 'ptgui': str(ptgui)})
            self.assertEqual(result['report']['added_points'], 2)
            self.assertEqual(bridge.call_args.args[0], [base, meteor])


if __name__ == '__main__':
    unittest.main()
