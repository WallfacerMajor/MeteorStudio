"""Display-only RAW tone and delayed Tk viewport regressions."""
import json
import os
import queue
import tempfile
import threading
import time
import tkinter as tk
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import tifffile

from meteor_screening import (
    MeteorScreeningWindow, ScreeningResult, match_screening_display_tone,
    read_screening_display_image, read_screening_image,
)


class ScreeningDisplayToneTests(unittest.TestCase):
    def test_display_raw_has_16bit_no_auto_bright_while_analysis_policy_is_unchanged(self):
        calls = []
        class Raw:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def postprocess(self, **kwargs):
                calls.append(kwargs)
                return np.full((24, 36, 3), 12000 if kwargs['output_bps'] == 16 else 120,
                               np.uint16 if kwargs['output_bps'] == 16 else np.uint8)
        reference = np.full((12, 18, 3), 45, np.uint8)
        with patch('meteor_screening.rawpy.imread', return_value=Raw()):
            display = read_screening_display_image(Path('frame.arw'), reference)
            analysis = read_screening_image(Path('frame.arw'), None)
        self.assertEqual(display.dtype, np.uint8)
        self.assertTrue(calls[0]['no_auto_bright'])
        self.assertEqual(calls[0]['output_bps'], 16)
        self.assertFalse(calls[1]['no_auto_bright'])
        self.assertEqual(calls[1]['output_bps'], 8)
        self.assertTrue(np.all(analysis == 120))

    def test_tone_curve_is_monotone_preserves_endpoints_and_input_pixels(self):
        source = np.repeat(np.arange(65536, dtype=np.uint16).reshape(256, 256, 1), 3, axis=2)
        reference = np.rint((source.astype(float) / 65535) ** 0.8 * 160).astype(np.uint8)
        before_source, before_reference = source.copy(), reference.copy()
        corrected = match_screening_display_tone(source, reference)
        self.assertTrue(np.all(corrected[0, 0] == 0))
        self.assertTrue(np.all(corrected[-1, -1] == 255))
        self.assertTrue(np.all(np.diff(corrected[..., 0].ravel().astype(int)) >= 0))
        np.testing.assert_array_equal(source, before_source)
        np.testing.assert_array_equal(reference, before_reference)

    def test_tiff_display_pixels_are_identical_to_original_read_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'meteor.tif'
            tifffile.imwrite(path, np.arange(60 * 90 * 3, dtype=np.uint16).reshape(60, 90, 3))
            np.testing.assert_array_equal(read_screening_display_image(path), read_screening_image(path, None))

    def test_display_cache_does_not_replace_analysis_pixels(self):
        analysis = np.full((24, 36, 3), 120, np.uint8)
        camera = np.full((24, 36, 3), 45, np.uint8)
        window = SimpleNamespace(preview_cache=OrderedDict([('raw', analysis)]),
                                 preview_cache_bytes=analysis.nbytes, preview_cache_budget=1 << 20,
                                 display_preview_cache=OrderedDict(), preview_path='raw',
                                 use_original_preview=SimpleNamespace(get=lambda: False))
        MeteorScreeningWindow._store_proxy_preview(window, 'raw', camera)
        self.assertIs(window.preview_cache['raw'], analysis)
        self.assertIs(MeteorScreeningWindow._source_preview(window), camera)

    def test_full_preview_callback_preserves_zoom_and_pan(self):
        messages = queue.Queue()
        image = np.zeros((48, 72, 3), np.uint8)
        messages.put(('full_preview', 2, 'source', 'frame.arw', image))
        window = SimpleNamespace(work_queue=messages, analysis_generation=2,
                                 source_dir=SimpleNamespace(get=lambda: 'source'), files=[Path('frame.arw')],
                                 full_preview_loading={'frame.arw'}, full_preview_active_path='frame.arw',
                                 _full_preview_failed=set(),
                                 preview_path='frame.arw', use_original_preview=SimpleNamespace(get=lambda: True),
                                 preview_zoom=2.3, preview_pan_x=31.0, preview_pan_y=-25.0,
                                 _store_full_preview=MagicMock(), _rebuild_preview_overlay=MagicMock(),
                                 _ensure_original_preview=MagicMock(),
                                 _update_preview_retry=MagicMock(),
                                 status=SimpleNamespace(set=MagicMock()), winfo_exists=lambda: False)
        MeteorScreeningWindow._poll_queue(window)
        self.assertEqual((window.preview_zoom, window.preview_pan_x, window.preview_pan_y), (2.3, 31.0, -25.0))
        window._rebuild_preview_overlay.assert_called_once()

    def test_full_decode_failure_keeps_camera_frame_and_viewport(self):
        output = queue.Queue()
        output.put(('full_preview_error', 2, 'source', 'frame.arw', 'synthetic failure'))
        value = {'enabled': True}
        camera = np.full((24, 36, 3), 45, np.uint8)
        window = SimpleNamespace(work_queue=output, analysis_generation=2,
                                 source_dir=SimpleNamespace(get=lambda: 'source'), full_preview_loading={'frame.arw'},
                                 full_preview_active_path='frame.arw', preview_path='frame.arw',
                                 use_original_preview=SimpleNamespace(get=lambda: value['enabled'], set=lambda enabled: value.update(enabled=enabled)),
                                 preview_cache=OrderedDict([('frame.arw', np.full_like(camera, 120))]),
                                 display_preview_cache=OrderedDict([('frame.arw', camera)]),
                                 full_preview_cache=OrderedDict(), _ensure_original_preview=MagicMock(),
                                 _update_preview_retry=MagicMock(),
                                 preview_zoom=2.3, preview_pan_x=31.0, preview_pan_y=-25.0,
                                 _rebuild_preview_overlay=MagicMock(), status=SimpleNamespace(set=MagicMock()), winfo_exists=lambda: False)
        MeteorScreeningWindow._poll_queue(window)
        self.assertIs(MeteorScreeningWindow._source_preview(window), camera)
        self.assertEqual((window.preview_zoom, window.preview_pan_x, window.preview_pan_y), (2.3, 31.0, -25.0))


if __name__ == '__main__':
    unittest.main()
