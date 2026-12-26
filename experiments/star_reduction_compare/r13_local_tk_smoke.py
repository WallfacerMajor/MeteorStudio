"""Real Tk local and dual export byte comparison against immutable R12."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module
import engine
from r2_fast_smoke import click, pump, wait
from r13_local_buffer_smoke import legacy


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory(prefix='star-r13-tk-', ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        source_dir, output_dir = root/'inputs', root/'outputs'
        source_dir.mkdir(); output_dir.mkdir()
        height, width = 519, 1025
        yy, xx = np.mgrid[:height, :width]
        background = np.full((height, width, 3), .14, np.float32)
        signal = (.84*np.exp(-((xx-700)**2+(yy-300)**2)/51)-.015).astype(np.float32)
        original = np.clip(background+signal[..., None], 0, 1)
        mask, starless = source_dir/'mask.fit', source_dir/'starless.fit'
        fits.writeto(mask, np.flipud(original-background).transpose(2, 0, 1))
        fits.writeto(starless, np.flipud(background).transpose(2, 0, 1))
        stamps = {path: (path.stat().st_size, path.stat().st_mtime_ns, digest(path))
                  for path in (mask, starless)}
        window = app_module.App()
        try:
            window.geometry('1200x800+0+0'); pump(window, .2)
            window.mode_combo.set('仅本地方案')
            window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window, window.empty_pair_button)
            with patch('app.filedialog.askopenfilename', side_effect=[str(starless), str(mask)]):
                click(window, window.pair_pick_buttons['starless'])
                click(window, window.pair_pick_buttons['stars'])
            with patch.object(engine, 'STREAM_PAIR_PIXELS', 0):
                click(window, window.pair_import_button)
                wait(window, lambda: not window.running)
                wait(window, lambda: window.live_key == window.preview_key())
            original_view, background_view = window.live_pair[0][0]
            amount = window.amount.get()/100
            expected_local = root/'r12-local.tif'
            legacy.write_reduced_tiff(expected_local, original_view, background_view,
                                      amount, 'local')
            high = SimpleNamespace(available=2*1024**3)
            with (patch.object(app_module, 'EXPORT_PIPELINE_PIXELS', 0),
                  patch.object(app_module.psutil, 'virtual_memory', return_value=high),
                  patch('app.filedialog.asksaveasfilename',
                        return_value=str(output_dir/'local.tif'))):
                click(window, window.export_button)
                wait(window, lambda: not window.running)
            assert digest(window.export_directory/'local.tif') == digest(expected_local)
            assert window.export_button.instate(['!disabled'])

            window.view_combo.set('三图对比')
            window.view_combo.event_generate('<<ComboboxSelected>>')
            wait(window, lambda: window.live_key == window.preview_key())
            assert window.export_button.instate(['!disabled'])
            expected_siril = root/'r12-siril.tif'
            legacy.write_reduced_tiff(expected_siril, original_view, background_view,
                                      amount, 'siril')
            with (patch.object(app_module, 'EXPORT_PIPELINE_PIXELS', 0),
                  patch.object(app_module.psutil, 'virtual_memory', return_value=high),
                  patch('app.filedialog.asksaveasfilename',
                        return_value=str(output_dir/'both.tif'))):
                click(window, window.export_button)
                wait(window, lambda: not window.running)
            assert digest(window.export_directory/'both-本地.tif') == digest(expected_local)
            assert digest(window.export_directory/'both-Siril.tif') == digest(expected_siril)
            metadata = json.loads((window.export_directory/'comparison.json')
                                  .read_text(encoding='utf-8'))
            assert metadata['siril_backend'] == '逐块等价公式'
            assert all((path.stat().st_size, path.stat().st_mtime_ns, digest(path)) == stamp
                       for path, stamp in stamps.items())
            print({'real_tk_local_and_dual_export': True,
                   '16bit_tiff_whole_sha_matches_r12': True,
                   'export_only_current_exact': True, 'inputs_read_only': True})
        finally:
            window.destroy()


if __name__ == '__main__':
    main()
