"""Focused true-Tk three-pane shared FITS viewport regression."""
import hashlib
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module
import engine
from r2_fast_smoke import click, pump, wait


def main():
    with tempfile.TemporaryDirectory(prefix='star-r12-preview-', ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        height, width = 800, 1200
        yy, xx = np.mgrid[:height, :width]
        background = np.full((height, width, 3), .12, np.float32)
        signal = (.85 * np.exp(-((xx-790)**2 + (yy-385)**2) / 31) +
                  .55 * np.exp(-((xx-270)**2 + (yy-615)**2) / 95)).astype(np.float32)
        original = np.clip(background + signal[..., None], 0, 1)
        stars, starless = root/'stars.fit', root/'starless.fit'
        fits.writeto(stars, np.flipud(original-background).transpose(2, 0, 1))
        fits.writeto(starless, np.flipud(background).transpose(2, 0, 1))
        stamps = {path: hashlib.sha256(path.read_bytes()).digest()
                  for path in (stars, starless)}

        real_strips = engine._preview_source_strips
        scan_calls = []
        def observed_strips(*args, **kwargs):
            scan_calls.append(args[2])
            return real_strips(*args, **kwargs)

        real_render = app_module.render_reduced_viewport_pair
        gate = threading.Event()
        first_band = threading.Event()
        hold = [True]
        def gated_render(*args, **kwargs):
            callback = kwargs['siril_partial']
            def tracked(begin, end, pixels):
                callback(begin, end, pixels)
                if hold[0] and not first_band.is_set():
                    first_band.set()
                    assert gate.wait(10), 'partial worker gate timed out'
            kwargs['siril_partial'] = tracked
            return real_render(*args, **kwargs)

        window = app_module.App()
        try:
            window.geometry('1000x620+0+0')
            pump(window, .2)
            window.mode_combo.set('同时计算')
            window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window, window.empty_pair_button)
            with patch('app.filedialog.askopenfilename', side_effect=[str(starless), str(stars)]):
                click(window, window.pair_pick_buttons['starless'])
                click(window, window.pair_pick_buttons['stars'])
            with (patch.object(engine, 'STREAM_PAIR_PIXELS', 0),
                  patch.object(app_module, 'STREAM_DISPLAY_PIXELS', 0),
                  patch.object(engine, '_preview_source_strips', side_effect=observed_strips),
                  patch.object(app_module, 'render_reduced_viewport_pair', side_effect=gated_render)):
                click(window, window.pair_import_button)
                wait(window, lambda: not window.running)
                wait(window, first_band.is_set)
                wait(window, lambda: bool(window.live_partial_tiles.get('Siril')) and
                     bool(window.live_partial_tiles.get('本地方案')))
                assert window.export_button.instate(['disabled'])
                first = window.live_partial_tiles['Siril'][0][0]
                first_local = window.live_partial_tiles['本地方案'][0][0]
                assert np.asarray(first).max() > 0
                pane_width = max(1, window.canvas.winfo_width()//3)
                for index, name in ((1, '本地方案'), (2, 'Siril')):
                    _, tx, ty = window.live_partial_tiles[name][0]
                    assert tx >= index*pane_width and tx < (index+1)*pane_width
                    assert any(window.canvas.type(item) == 'image' and
                               window.canvas.coords(item) == [tx, ty]
                               for item in window.canvas.find_all()), (name, tx, ty)
                gate.set()
                wait(window, lambda: window.live_key == window.preview_key())
                assert len(scan_calls) == 1, scan_calls
                assert window.export_button.instate(['!disabled'])

                pair = window.live_pair[0][0][0].pair
                source_box = window.live_tiles['Siril'][3]
                size = window.live_tiles['Siril'][0].size
                original_roi = app_module.ViewportArray(pair.original, *source_box)
                background_roi = app_module.ViewportArray(pair.background, *source_box)
                for name, method in (('本地方案', 'local'), ('Siril', 'siril')):
                    expected = engine.render_reduced_viewport(
                        original_roi, background_roi, window.amount.get()/100, method, size)
                    assert np.array_equal(np.asarray(window.live_tiles[name][0]), expected), name
                pane_width = max(1, window.canvas.winfo_width()//3)
                image_items = [item for item in window.canvas.find_all()
                               if window.canvas.type(item) == 'image']
                assert len(image_items) == 3, image_items
                for index, name in enumerate(window.names()):
                    item = image_items[index]
                    tile, local_x, local_y = window.live_tiles[name][:3]
                    assert window.canvas.coords(item) == [index*pane_width+local_x, local_y], name
                    pixels = np.asarray(tile)
                    py, px = np.unravel_index(np.argmax(pixels[:, :, 0]), pixels.shape[:2])
                    image_name = window.canvas.itemcget(item, 'image')
                    shown = tuple(int(value) for value in
                                  window.tk.call(image_name, 'get', int(px), int(py)))
                    assert shown == tuple(int(value) for value in pixels[py, px]), (name, shown)
                assert np.array_equal(np.asarray(first),
                                      np.asarray(window.live_tiles['Siril'][0])[:first.height])
                assert np.array_equal(np.asarray(first_local),
                                      np.asarray(window.live_tiles['本地方案'][0])[:first_local.height])

                hold[0] = True
                gate.clear()
                first_band.clear()
                coords = window.scale.coords()
                y = int(coords[1])
                x = int(window.scale.winfo_width()*.73)
                window.scale.event_generate('<ButtonPress-1>', x=int(coords[0]), y=y)
                window.scale.event_generate('<B1-Motion>', x=x, y=y, state=0x100)
                window.scale.event_generate('<ButtonRelease-1>', x=x, y=y)
                wait(window, first_band.is_set)
                old_key = window.preview_key()
                assert window.export_button.instate(['disabled'])
                x = int(window.scale.winfo_width()*.94)
                window.scale.event_generate('<ButtonPress-1>', x=int(window.scale.coords()[0]), y=y)
                window.scale.event_generate('<B1-Motion>', x=x, y=y, state=0x100)
                window.scale.event_generate('<ButtonRelease-1>', x=x, y=y)
                pump(window, .13)
                assert window.preview_key() != old_key
                gate.set()
                hold[0] = False
                wait(window, lambda: window.live_key == window.preview_key())
                pump(window, .25)
                assert window.live_key != old_key
                assert window.export_button.instate(['!disabled'])

                # The old three-pane worker must not paint after switching views.
                hold[0] = True
                gate.clear()
                first_band.clear()
                x = int(window.scale.winfo_width()*.68)
                window.scale.event_generate('<ButtonPress-1>', x=int(window.scale.coords()[0]), y=y)
                window.scale.event_generate('<B1-Motion>', x=x, y=y, state=0x100)
                window.scale.event_generate('<ButtonRelease-1>', x=x, y=y)
                wait(window, first_band.is_set)
                old_view_key = window.preview_key()
                window.view_combo.set('Siril')
                window.view_combo.event_generate('<<ComboboxSelected>>')
                pump(window, .13)
                gate.set()
                hold[0] = False
                wait(window, lambda: window.live_key == window.preview_key())
                assert window.preview_key() != old_view_key
                assert window.names() == ('Siril',)
                assert not window.live_partial_tiles.get('Siril')

                # A constrained-memory three-pane fit still runs two serial
                # legacy renderers; the shared pipeline never starts.
                prior_scans = len(scan_calls)
                with patch.object(app_module.psutil, 'virtual_memory',
                                  return_value=SimpleNamespace(available=500*1024**2)):
                    window.view_combo.set('三图对比')
                    window.view_combo.event_generate('<<ComboboxSelected>>')
                    wait(window, lambda: window.live_key == window.preview_key())
                assert len(scan_calls) == prior_scans + 2, scan_calls

                # A native 1:1 viewport continues through the legacy exact path.
                previous_scans = len(scan_calls)
                click(window, window.actual_button)
                wait(window, lambda: window.live_key == window.preview_key())
                assert len(scan_calls) == previous_scans, scan_calls
            assert all(hashlib.sha256(path.read_bytes()).digest() == digest
                       for path, digest in stamps.items())
            print({'three_pane_shared_native_scans': 1,
                   'both_exact_bands_displayed_before_exact': True,
                   'both_exact_tiles_equal_legacy': True,
                   'middle_and_right_canvas_positions_pixels': True,
                   'old_strength_rejected': True,
                   'old_view_rejected': True,
                   'low_memory_legacy_two_scans': True,
                   'one_to_one_legacy_native_path': True,
                   'inputs_read_only': True})
        finally:
            gate.set()
            window.destroy()


if __name__ == '__main__':
    main()
