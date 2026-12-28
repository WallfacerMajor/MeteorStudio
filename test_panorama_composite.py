import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from panorama_composite import (FORMAT, export_project, load_project, save_project,
                                read_base_roi, cli_edit, attach_alignment)
from panorama_composite import preview_roi
from panorama_composite import _blend_roi
from panorama_composite import _prepare_track
from panorama_composite import rewrite_classic_tiff


class PanoramaCompositeTest(unittest.TestCase):
    def test_new_geometry_cannot_reuse_stale_visibility_approval(self):
        base = str(Path(tempfile.gettempdir()) / 'panorama_visibility_base.tif')
        raw = str(Path(tempfile.gettempdir()) / 'panorama_visibility_raw.nef')
        old = {'id': 'm1', 'source_raw': raw, 'status': 'review_visibility',
               'enabled': False, 'geometry_status': 'verified',
               'visibility_status': 'unknown', 'visibility_source': 'user_confirmed',
               'target_endpoints_xy': [[10, 10], [20, 20]]}
        found = {'id': 'm1', 'source_raw': raw, 'status': 'review_visibility',
                 'geometry_status': 'verified', 'visibility_status': 'unknown',
                 'target_endpoints_xy': [[10, 10], [20, 20]]}
        project = {'base_path': base, 'tracks': [old]}
        manifest = {'base_path': base, 'tracks': [found]}
        attach_alignment(project, manifest)
        self.assertEqual(old['status'], 'review_visibility')
        self.assertFalse(old['enabled'])
        self.assertNotIn('visibility_source', old)
        old.update(status='verified', enabled=False,
                   visibility_status='explicit_review', visibility_source='user_confirmed')
        attach_alignment(project, manifest)
        self.assertEqual(old['status'], 'verified')
        self.assertEqual(old['visibility_status'], 'explicit_review')
        self.assertFalse(old['enabled'])
        old.update(enabled=True, target_endpoints_xy=[[100, 100], [200, 200]])
        attach_alignment(project, manifest)
        self.assertEqual(old['status'], 'review_visibility')
        self.assertFalse(old['enabled'])
        self.assertNotIn('visibility_source', old)

    def test_projected_sensor_edge_has_no_false_bright_wedge(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            patch = np.full((80, 100, 3), 20000, np.uint16)
            patch[:, :30] = 0
            path = root / 'edge.tif'
            tifffile.imwrite(path, patch, photometric='rgb')
            track = {'id': 'edge', 'enabled': True, 'status': 'verified',
                     'aligned_rgb16': str(path), 'aligned_offset_xy': [0, 0],
                     'target_endpoints_xy': [[20, 40], [85, 40]],
                     'mask_width_px': 8, 'feather_px': 2, 'exposure_ev': 0}
            _, signal, weight = _prepare_track(track, [80, 100, 3])
            self.assertEqual(float(signal[:, :30].max()), 0)
            self.assertLess(float(signal.max()), 5)
            self.assertLess(float(weight[40, 31]), float(weight[40, 50]))
            patch[40, 55:77] = 42000
            tifffile.imwrite(path, patch, photometric='rgb')
            _, signal, _ = _prepare_track(track, [80, 100, 3])
            self.assertGreater(float(signal[40, 65, 0]), 10000)

    def test_export_preserves_alpha_icc_and_untouched_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'input').mkdir()
            (root / 'raw').mkdir()
            base = np.zeros((128, 160, 4), np.uint16)
            base[:, :, :3] = 12000
            base[:, :, 3] = np.arange(160, dtype=np.uint16)[None, :] * 400
            base[55:62, 60:64, 3] = 0
            icc = b'test-icc-profile' * 20
            base_path = root / 'input' / 'base.tif'
            tifffile.imwrite(base_path, base, photometric='rgb', extrasamples=['unassalpha'],
                             rowsperstrip=16, compression='deflate', iccprofile=icc)
            legacy_path = root / 'input' / 'legacy_bigtiff.tif'
            tifffile.imwrite(legacy_path, base, bigtiff=True, photometric='rgb',
                             extrasamples=['unassalpha'], rowsperstrip=17,
                             compression='deflate', predictor=2, iccprofile=icc)
            classic_path = rewrite_classic_tiff(legacy_path, root / 'classic_copy.tif')
            with tifffile.TiffFile(classic_path) as copied:
                self.assertFalse(copied.is_bigtiff)
                self.assertEqual(int(copied.pages[0].compression), 8)
                self.assertEqual(bytes(copied.pages[0].tags[34675].value), icc)
                np.testing.assert_array_equal(copied.asarray(), base)
            np.testing.assert_array_equal(read_base_roi(base_path, (17, 13, 74, 49)), base[13:49, 17:74])
            patch = np.full((40, 50, 3), 12000, np.uint16)
            for index in range(6, 45):
                patch[7 + index // 2, index] = 36000
            patch_path = root / 'aligned.tif'
            tifffile.imwrite(patch_path, patch, photometric='rgb')
            track = {'id': 'm1', 'night': '12.14', 'enabled': True,
                     'status': 'verified', 'source_raw': str(root / 'raw' / 'source.ARW'),
                     'aligned_rgb16': str(patch_path), 'aligned_offset_xy': [40, 40],
                     'target_endpoints_xy': [[46, 50], [84, 69]],
                     'mask_width_px': 8, 'feather_px': 2, 'exposure_ev': 0,
                     'blend_mode': 'screen'}
            second = {**track, 'id': 'm2', 'aligned_offset_xy': [95, 40],
                      'target_endpoints_xy': [[101, 50], [139, 69]], 'exposure_ev': .25}
            disabled = {**track, 'id': 'm3', 'enabled': False,
                        'aligned_offset_xy': [40, 80],
                        'target_endpoints_xy': [[46, 90], [84, 109]]}
            project = {'format': FORMAT, 'night': '12.14', 'base_path': str(base_path),
                       'base_shape': list(base.shape), 'output_mode': 'combined',
                       'global_exposure_ev': 0, 'tracks': [track, second, disabled]}
            project_path = save_project(project, root / 'project.json')
            self.assertEqual(load_project(project_path)['tracks'][0]['id'], 'm1')
            report = export_project(project_path, root / 'out')
            layered_report = export_project(project_path, root / 'out', export_meteor_layer=True)
            with tifffile.TiffFile(report['output_tiff']) as result:
                self.assertFalse(result.is_bigtiff)
                self.assertEqual(int(result.pages[0].compression), 8)
                self.assertEqual(result.pages[0].shape, base.shape)
                self.assertEqual(bytes(result.pages[0].tags[34675].value), icc)
                actual = result.asarray()
            np.testing.assert_array_equal(actual[:, :, 3], base[:, :, 3])
            np.testing.assert_array_equal(tifffile.imread(layered_report['output_tiff']), actual)
            with tifffile.TiffFile(layered_report['meteor_layer_tiff']) as layer_tif:
                self.assertFalse(layer_tif.is_bigtiff)
                self.assertEqual(int(layer_tif.pages[0].compression), 8)
                self.assertEqual(layer_tif.pages[0].shape, (128, 160, 3))
                self.assertEqual(layer_tif.pages[0].dtype, np.uint16)
                self.assertEqual(bytes(layer_tif.pages[0].tags[34675].value), icc)
                layer = layer_tif.asarray()
            self.assertFalse(np.any(layer[:30]))
            self.assertFalse(np.any(layer[80:120, 40:90]))
            self.assertFalse(np.any(layer[base[:, :, 3] == 0]))
            np.testing.assert_array_equal(actual[base[:, :, 3] == 0, :3], base[base[:, :, 3] == 0, :3])
            recomposed = base[:, :, :3].copy()
            _blend_roi(recomposed, layer, 'screen')
            self.assertLessEqual(int(np.abs(recomposed.astype(np.int32) - actual[:, :, :3]).max()), 2)
            add_project = load_project(project_path)
            for item in add_project['tracks']:
                item['blend_mode'] = 'add'
            add_path = save_project(add_project, root / 'add.json')
            add_report = export_project(add_path, root / 'out', export_meteor_layer=True)
            add_layer = tifffile.imread(add_report['meteor_layer_tiff'])
            add_full = tifffile.imread(add_report['output_tiff'])
            add_recomposed = base[:, :, :3].copy()
            _blend_roi(add_recomposed, add_layer, 'add')
            self.assertLessEqual(int(np.abs(add_recomposed.astype(np.int32) - add_full[:, :, :3]).max()), 2)
            add_project['tracks'][1]['blend_mode'] = 'screen'
            mixed_path = save_project(add_project, root / 'mixed.json')
            with self.assertRaisesRegex(ValueError, '混用滤色与线性减淡'):
                export_project(mixed_path, root / 'out', export_meteor_layer=True)
            np.testing.assert_array_equal(actual[:30, :, :3], base[:30, :, :3])
            self.assertGreater(int(actual[59, 65, 0]), int(base[59, 65, 0]))
            edited = cli_edit({'project_path': str(project_path), 'output_dir': str(root),
                               'action': 'global_exposure', 'global_exposure_ev': .5})
            changed_project = load_project(edited['project_path'])
            self.assertEqual(changed_project['global_exposure_ev'], .5)
            self.assertEqual(changed_project['tracks'][1]['exposure_ev'], .25)
            boosted = tifffile.imread(export_project(edited['project_path'], root / 'out')['output_tiff'])
            self.assertGreater(int(boosted[59, 65, 0]), int(actual[59, 65, 0]))
            self.assertGreater(int(boosted[59, 120, 0]), int(actual[59, 120, 0]))
            np.testing.assert_array_equal(boosted[80:120, 40:90, :], actual[80:120, 40:90, :])
            np.testing.assert_array_equal(boosted[:30, :, :], actual[:30, :, :])
            local = preview_roi(edited['project_path'], (0, 0, 160, 128), root / 'out')
            np.testing.assert_array_equal(tifffile.imread(local['roi_tiff']), boosted)
            pending = load_project(project_path)
            pending['tracks'][0]['enabled'] = False
            count = attach_alignment(pending, {'base_path': str(base_path), 'tracks': [
                {'id': 'm1', 'source_raw': str(root / 'raw' / 'source.ARW'),
                 'geometry_status': 'verified', 'visibility_status': 'unknown',
                 'status': 'review_visibility', 'aligned_rgb16': str(patch_path)}]})
            self.assertEqual(count, 1)
            self.assertEqual(pending['tracks'][0]['status'], 'review_visibility')
            self.assertFalse(pending['tracks'][0]['enabled'])


if __name__ == '__main__':
    unittest.main()
