"""Alignment manifest handoff keeps projected and original geometry distinct."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from meteor_cli_alignment import handoff, inspect


ARTIFACTS = Path(__file__).parent / 'review-artifacts' / 'rework-alignment-cli-01'


class AlignmentCliTests(unittest.TestCase):
    def test_handoff_tracks_and_source_decision(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            root = Path(directory)
            input_dir = root / 'input'; input_dir.mkdir()
            layer_dir = root / 'aligned_layers'; layer_dir.mkdir()
            source = input_dir / '原始.tif'
            layer = layer_dir / '对齐.tif'
            base = layer_dir / '参考.tif'
            pixels = np.full((48, 64, 3), 12000, dtype=np.uint16)
            for path in (source, layer, base):
                tifffile.imwrite(path, pixels, photometric='rgb')
            data = {'project_dir': str(root), 'project_file': str(root / 'project.pts'),
                    'base_layer': str(base), 'items': [{
                        'source': str(source), 'output_layer': str(layer), 'status': '已导出',
                        'confirmed_tracks': [{'start_normalized': [0.1, 0.1],
                            'end_normalized': [0.3, 0.3]}],
                        'aligned_tracks': [{'start_normalized': [0.1, 0.1],
                            'end_normalized': [0.3, 0.3],
                            'aligned_start_normalized': [0.5, 0.5],
                            'aligned_end_normalized': [0.7, 0.7]}]}]}
            manifest = root / 'alignment_manifest.json'
            manifest.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            self.assertTrue(inspect({'manifest_path': str(manifest)})['ready'])
            output = root / 'result'; output.mkdir()
            aligned = handoff({'manifest_path': str(manifest), 'output_dir': str(output)})
            aligned_data = json.loads(Path(aligned['project_path']).read_text(encoding='utf-8'))
            stroke = aligned_data['strokes'][str(layer)][0]
            self.assertEqual(stroke['points'][0], [0.5, 0.5])
            self.assertEqual(stroke['source_mode'], 'aligned')
            self.assertEqual(aligned_data['original_sources'][str(layer)], str(source))
            original = handoff({'manifest_path': str(manifest), 'output_dir': str(output),
                                'decisions': {source.as_posix(): 'original'}})
            original_data = json.loads(Path(original['project_path']).read_text(encoding='utf-8'))
            stroke = original_data['strokes'][str(layer)][0]
            self.assertEqual(stroke['points'][0], [0.1, 0.1])
            self.assertEqual(stroke['source_mode'], 'original')
            self.assertNotEqual(aligned['project_path'], original['project_path'])
            with self.assertRaises(ValueError):
                handoff({'manifest_path': str(manifest), 'output_dir': str(output),
                         'decisions': {str(source): 'discard'}})
            fallback = input_dir / '待处理.jpg'
            Image.fromarray(np.full((48, 64, 3), 45, dtype=np.uint8)).save(fallback)
            data['items'].append({'source': str(fallback), 'output_layer': str(fallback),
                'status': '已输出（原始状态）', 'confirmed_tracks': [], 'aligned_tracks': []})
            manifest.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            mixed = handoff({'manifest_path': str(manifest), 'output_dir': str(output)})
            mixed_data = json.loads(Path(mixed['project_path']).read_text(encoding='utf-8'))
            self.assertEqual(mixed['selected'], 2)
            self.assertIn(str(fallback), mixed_data['strokes'])
            self.assertEqual(mixed_data['original_sources'][str(fallback)], str(fallback))


if __name__ == '__main__':
    unittest.main()
