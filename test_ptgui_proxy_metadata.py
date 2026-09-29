"""Large TIFF metadata and the control-point UI's proxy-writing boundary."""
import hashlib
import json
import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from alignment_workspace import AlignmentWorkspace
from ptgui_pipeline import _read_rgb8, make_ptgui_sky_proxy, read_lens_info


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _large_tiff(path, focal=35, equivalent=52, nested=True):
    exif = TiffImagePlugin.ImageFileDirectory_v2()
    exif[270] = 'Photoshop metadata ' + 'X' * 70000
    lens = {37386: TiffImagePlugin.IFDRational(focal, 1), 41989: equivalent}
    if nested:
        exif[34665] = lens
    else:
        exif.update(lens)
    Image.new('RGB', (96, 64), (35, 47, 60)).save(path, tiffinfo=exif)


class PtguiProxyMetadataTests(unittest.TestCase):
    def test_oversized_nested_exif_is_reproduced_and_proxy_is_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'large.tif', Path(folder) / 'proxy.jpg'
            _large_tiff(source)
            before = _digest(source)
            with Image.open(source) as image:
                old_payload = image.getexif().tobytes()
            self.assertGreater(len(old_payload), 65533)
            with self.assertRaisesRegex(ValueError, 'EXIF data is too long') as old_error:
                Image.new('RGB', (96, 64)).save(Path(folder) / 'old-copy.jpg', exif=old_payload)
            lens = read_lens_info(source, 14, 43.2666)
            self.assertEqual(lens.focal_length, 35)
            self.assertEqual(lens.equivalent_35mm, 52)
            self.assertAlmostEqual(lens.sensor_diagonal, 43.2666 * 35 / 52)
            make_ptgui_sky_proxy(source, output, np.full((16, 24), 255, np.uint8))
            with Image.open(output) as image:
                self.assertEqual(image.size, (96, 64))
                self.assertEqual(image.format, 'JPEG')
                self.assertEqual(len(image.getexif()), 0)
                self.assertLessEqual(max(abs(a - b) for a, b in
                                         zip(image.getpixel((40, 30)), (35, 47, 60))), 2)
            self.assertEqual(_digest(source), before)
            artifact = Path(__file__).parent / 'review-artifacts/ptgui-proxy-exif-20260928'
            artifact.mkdir(parents=True, exist_ok=True)
            (artifact / 'large-tiff-reproduction.json').write_text(json.dumps({
                'source': 'temporary Pillow TIFF with 70KiB ImageDescription and nested EXIF lens',
                'old_exif_bytes': len(old_payload), 'old_error': str(old_error.exception),
                'new_jpeg_size': [96, 64], 'new_jpeg_exif_tag_count': 0,
                'original_focal_mm': lens.focal_length,
                'original_equivalent_35mm': lens.equivalent_35mm,
                'source_sha256_unchanged': True,
            }, ensure_ascii=False, indent=2), encoding='utf-8')

    def test_plain_and_rotated_jpeg_pixels_have_no_stale_orientation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plain = root / 'plain.png'
            Image.new('RGB', (30, 20), (80, 90, 100)).save(plain)
            make_ptgui_sky_proxy(plain, root / 'plain.jpg', np.full((5, 8), 255, np.uint8))
            with Image.open(root / 'plain.jpg') as image:
                self.assertEqual(image.size, (30, 20))
                self.assertEqual(len(image.getexif()), 0)
            oriented = root / 'oriented.jpg'
            rgb = np.zeros((60, 100, 3), np.uint8)
            rgb[:25, :35] = (240, 15, 10)
            exif = Image.Exif()
            exif[274] = 6
            exif[37386] = TiffImagePlugin.IFDRational(24, 1)
            Image.fromarray(rgb).save(oriented, exif=exif)
            before = _digest(oriented)
            expected = _read_rgb8(oriented)
            self.assertEqual(read_lens_info(oriented).focal_length, 24)
            proxy = root / 'oriented_proxy.jpg'
            make_ptgui_sky_proxy(oriented, proxy, np.full((15, 25), 255, np.uint8))
            with Image.open(proxy) as image:
                self.assertEqual(image.size, (60, 100))
                self.assertIsNone(image.getexif().get(274))
                np.testing.assert_array_equal(np.asarray(ImageOps.exif_transpose(image)), np.asarray(image))
                delta = np.abs(np.asarray(image, np.int16) - expected.astype(np.int16))
                self.assertLess(float(delta.mean()), 5)
            self.assertEqual(_digest(oriented), before)

    def test_save_errors_are_not_suppressed(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'plain.png'
            Image.new('RGB', (30, 20)).save(source)
            with patch.object(Image.Image, 'save', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    make_ptgui_sky_proxy(source, Path(folder) / 'out.jpg',
                                         np.full((5, 8), 255, np.uint8))

    def test_real_tk_click_reaches_both_proxies_before_external_tool_boundary(self):
        personal = Path(os.environ.get('APPDATA', str(Path.home()))) / 'MeteorComposer'
        protected = [personal / name for name in ('screening_autosave.json',
            'screening_analysis_checkpoint.json', 'models/meteor_ranker_user.json')]
        before_protected = {str(p): _digest(p) for p in protected}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'APPDATA': folder}):
            root_dir = Path(folder)
            base = root_dir / 'base.tif'
            source_dir = root_dir / 'sources'
            source_dir.mkdir()
            source = source_dir / 'meteor.tif'
            output = root_dir / 'output'
            _large_tiff(base, 35, 52, nested=True)
            _large_tiff(source, 20, 32, nested=False)
            input_hashes = {_p.name: _digest(_p) for _p in (base, source)}
            ptgui, siril = root_dir / 'ptgui.exe', root_dir / 'siril-cli.exe'
            ptgui.touch(); siril.touch()
            stars = np.asarray([(x, y) for y in (4, 8, 12) for x in (5, 10, 15, 20)], np.float32)
            pairs = [(np.asarray((x, y), np.float32), np.asarray((x, y), np.float32))
                     for x, y in stars[:8]]
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                self.skipTest(f'Tk unavailable: {exc}')
            root.withdraw()
            app = None
            reached = []
            events = []
            def pump_until(predicate, seconds=12):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    root.update()
                    if predicate():
                        return
                    time.sleep(.01)
                self.fail('Timed out waiting for control-point worker')
            def click(button):
                root.update()
                self.assertTrue(button.winfo_ismapped())
                x, y = button.winfo_width() // 2, button.winfo_height() // 2
                events.append({'button': button.cget('text'), 'x': x, 'y': y,
                               'screen_x': button.winfo_rootx() + x,
                               'screen_y': button.winfo_rooty() + y})
                button.event_generate('<ButtonPress-1>', x=x, y=y)
                button.event_generate('<ButtonRelease-1>', x=x, y=y)
                root.update()
            def stop_before_ptgui(*args, **kwargs):
                reached.append(args[0])
                raise RuntimeError('PTGui invocation boundary')
            try:
                app = AlignmentWorkspace(root, lambda _: None, control_points_only=True)
                app.geometry('1120x800+80+80')
                app.autosave_path = root_dir / 'isolated_autosave.json'
                app.base_path.set(str(base))
                app.meteor_dir.set(str(source_dir))
                app.output_dir.set(str(output))
                app.ptgui_path.set(str(ptgui))
                app.siril_path.set(str(siril))
                with patch('toolbox.require_software', return_value={'ptgui': ptgui, 'siril': siril}), \
                     patch('ptgui_pipeline.siril_find_stars', return_value=(stars, 'mock Siril catalogue')), \
                     patch('ptgui_pipeline.match_star_pairs', return_value=(pairs, .4)), \
                     patch('ptgui_pipeline._run', side_effect=stop_before_ptgui), \
                     patch('alignment_workspace.messagebox.askyesno', return_value=False):
                    click(app.scan_button)
                    pump_until(lambda: len(app.items) == 1 and not app.running)
                    self.assertEqual(app.tree.item('0', 'values')[1], '20.0mm')
                    click(app.run_button)
                    pump_until(lambda: app.last_result is not None and not app.running)
                self.assertTrue(reached)
                self.assertIn('-createproject', reached[0])
                result = app.last_result
                proxies = Path(result.project_dir) / 'cache' / 'ptgui_full_proxies'
                for name in ('base_sky_full.jpg', 'meteor_sky_full.jpg'):
                    with Image.open(proxies / name) as image:
                        self.assertEqual(image.format, 'JPEG')
                        self.assertEqual(len(image.getexif()), 0)
                self.assertIn('PTGui invocation boundary', result.items[0].message)
                self.assertEqual(result.items[0].focal_length, 20)
                self.assertEqual(result.items[0].focal_source, 'EXIF')
                self.assertEqual({_p.name: _digest(_p) for _p in (base, source)}, input_hashes)
                self.assertEqual({str(p): _digest(p) for p in protected}, before_protected)
                artifact = Path(__file__).parent / 'review-artifacts/ptgui-proxy-exif-20260928'
                artifact.mkdir(parents=True, exist_ok=True)
                (artifact / 'real-tk-boundary.json').write_text(json.dumps({
                    'passed': True, 'source_sha256': _digest(Path(__file__).parent / 'ptgui_pipeline.py'),
                    'events': events, 'reference_focal_mm': read_lens_info(base).focal_length,
                    'source_focal_mm': result.items[0].focal_length,
                    'full_proxy_names': ['base_sky_full.jpg', 'meteor_sky_full.jpg'],
                    'external_boundary': 'Siril catalogue and star pairing mocked; PTGui invocation stopped before process launch',
                    'source_hashes_unchanged': True, 'personal_files_hashes_unchanged': True,
                }, ensure_ascii=False, indent=2), encoding='utf-8')
            finally:
                if app is not None:
                    app.destroy()
                root.destroy()


if __name__ == '__main__':
    unittest.main()
