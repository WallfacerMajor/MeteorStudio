import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image, ImageOps

import shared_photo_cache as cache


class SharedPhotoCacheTests(unittest.TestCase):
    def setUp(self):
        cache.clear_cache()

    def tearDown(self):
        cache.clear_cache()

    def test_tiff_decode_reused_across_alignment_composite_and_color_preview(self):
        from meteor_composer_core import read_image, read_image_for_preview
        from meteor_screening_core import read_screening_image
        from ptgui_pipeline import _read_rgb8
        from starpoint_bridge.bridge import read_raster
        from white_balance import read_source
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            image = np.full((192, 256, 3), 8400, np.uint16)
            image[:, :, 1] += np.arange(256, dtype=np.uint16)[None, :]
            tifffile.imwrite(path, image, photometric='rgb')
            original = tifffile.imread
            calls = []
            def counted(source, *args, **kwargs):
                calls.append(str(source))
                return original(source, *args, **kwargs)
            with patch.object(tifffile, 'imread', side_effect=counted):
                screened = read_screening_image(path, None)
                aligned_proxy = _read_rgb8(path)
                composite = read_image_for_preview(path)
                color = read_source(path, reuse_decode=True)
                controls = read_raster(path)
                self.assertEqual(len(calls), 1)
                self.assertTrue(np.array_equal(composite, image))
                self.assertTrue(np.array_equal(screened, image // 257))
                self.assertTrue(np.array_equal(aligned_proxy, image >> 8))
                self.assertTrue(np.array_equal(color, image))
                self.assertTrue(np.array_equal(controls, image))
                self.assertEqual(cache.cache_stats()['hits'], 4)
                self.assertFalse(composite.flags.writeable)
                # Final source reads do not use the preview cache.
                self.assertTrue(np.array_equal(read_image(path), image))
                self.assertEqual(len(calls), 2)

    def test_cli_workflow_reuses_decode_across_laboratory_and_color_steps(self):
        from meteor_cli_workflow import run
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.full((128, 160, 3), 21000, np.uint16), photometric='rgb')
            original = tifffile.imread
            calls = []
            def counted(source, *args, **kwargs):
                calls.append(str(source))
                return original(source, *args, **kwargs)
            with patch.object(tifffile, 'imread', side_effect=counted):
                result = run({'steps': [
                    {'id': 'quality', 'command': 'laboratory.metrics',
                     'input': {'source': str(path)}},
                    {'id': 'neutral', 'command': 'color.white_balance.sample',
                     'input': {'source': str(path), 'x': 75, 'y': 60}},
                ]})
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(len(calls), 1)
            self.assertEqual(cache.cache_stats()['misses'], 1)
            self.assertGreaterEqual(cache.cache_stats()['hits'], 1)

    def test_jpeg_and_png_full_rgb_reused_without_changing_pixels(self):
        from meteor_composer_core import read_image, read_image_for_preview
        from meteor_screening_core import read_screening_image
        from ptgui_pipeline import _read_rgb8
        from white_balance import read_source
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pixels = np.arange(72 * 96 * 3, dtype=np.uint32).reshape(72, 96, 3)
            pixels = (pixels % 251).astype(np.uint8)
            for suffix in ('.jpg', '.png'):
                with self.subTest(suffix=suffix):
                    cache.clear_cache()
                    path = root / ('source' + suffix)
                    Image.fromarray(pixels, 'RGB').save(path)
                    old_pixels = read_image(path)
                    with patch.object(cache, '_decode_pillow_rgb', wraps=cache._decode_pillow_rgb) as decoder:
                        self.assertTrue(np.array_equal(_read_rgb8(path), old_pixels))
                        self.assertTrue(np.array_equal(read_image_for_preview(path), old_pixels))
                        self.assertTrue(np.array_equal(read_screening_image(path, None), old_pixels))
                        if suffix == '.jpg':
                            self.assertTrue(np.array_equal(read_source(path, reuse_decode=True),
                                                           old_pixels.astype(np.uint16) * 257))
                        self.assertEqual(decoder.call_count, 1)
            rotated = root / 'rotated.jpg'
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(pixels, 'RGB').save(rotated, exif=exif)
            grayscale = root / 'grayscale.png'
            Image.fromarray(pixels[:, :, 0], 'L').save(grayscale)
            for path in (rotated, grayscale):
                with self.subTest(path=path.name):
                    cache.clear_cache()
                    with Image.open(path) as image:
                        expected = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
                    self.assertTrue(np.array_equal(cache.cached_pillow_rgb(path), expected))
                    self.assertTrue(np.array_equal(_read_rgb8(path), expected))
                    self.assertTrue(np.array_equal(read_image_for_preview(path), expected))

    def test_file_change_and_caller_mutation_cannot_poison_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.full((24, 32, 3), 1000, np.uint16), photometric='rgb')
            first = cache.cached_tiff_array(path)
            first[:] = 0
            self.assertEqual(int(cache.cached_tiff_array(path, copy=False)[0, 0, 0]), 1000)
            with self.assertRaises(ValueError):
                cache.cached_tiff_array(path, copy=False)[0, 0, 0] = 2
            time.sleep(.002)
            tifffile.imwrite(path, np.full((24, 32, 3), 2200, np.uint16), photometric='rgb')
            self.assertEqual(int(cache.cached_tiff_array(path, copy=False)[0, 0, 0]), 2200)
            self.assertEqual(cache.cache_stats()['items'], 1)

    def test_concurrent_one_flight_and_error_does_not_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.full((32, 48, 3), 1200, np.uint16), photometric='rgb')
            original = tifffile.imread
            calls = []
            gate = threading.Barrier(6)
            def slow(source):
                calls.append(1)
                time.sleep(.05)
                return original(source)
            with patch.object(cache.tifffile, 'imread', side_effect=slow):
                def worker(_index):
                    gate.wait()
                    return int(cache.cached_tiff_array(path)[0, 0, 0])
                with ThreadPoolExecutor(max_workers=6) as pool:
                    self.assertEqual(list(pool.map(worker, range(6))), [1200] * 6)
            self.assertEqual(len(calls), 1)
            self.assertEqual(cache.cache_stats()['waits'], 5)
            cache.clear_cache()
            with patch.object(cache.tifffile, 'imread', side_effect=ValueError('decode failed')):
                with self.assertRaisesRegex(ValueError, 'decode failed'):
                    cache.cached_tiff_array(path)
            self.assertEqual(cache.cache_stats()['items'], 0)
            self.assertEqual(cache.cache_stats()['flights'], 0)

    def test_clear_during_flight_prevents_old_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.full((12, 16, 3), 1, np.uint16), photometric='rgb')
            started, release = threading.Event(), threading.Event()
            calls = []
            def decoder(_path):
                calls.append(1)
                number = len(calls)
                if number == 1:
                    started.set()
                    self.assertTrue(release.wait(2))
                return np.full((12, 16, 3), number, np.uint16)
            with patch.object(cache.tifffile, 'imread', side_effect=decoder):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(cache.cached_tiff_array, path, copy=False)
                    self.assertTrue(started.wait(2))
                    cache.clear_cache()
                    second = cache.cached_tiff_array(path, copy=False)
                    self.assertEqual(int(second[0, 0, 0]), 2)
                    release.set()
                    self.assertEqual(int(first.result(timeout=2)[0, 0, 0]), 1)
                    self.assertEqual(int(cache.cached_tiff_array(path, copy=False)[0, 0, 0]), 2)
            self.assertEqual(len(calls), 2)
            self.assertEqual(cache.cache_stats()['items'], 1)

    def test_replacement_during_decode_is_rejected_then_new_file_loads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, replacement = root / 'source.tif', root / 'replacement.tif'
            tifffile.imwrite(path, np.full((12, 16, 3), 1, np.uint16), photometric='rgb')
            tifffile.imwrite(replacement, np.full((12, 16, 3), 2, np.uint16), photometric='rgb')
            original = tifffile.imread
            started, release = threading.Event(), threading.Event()
            def slow(source):
                value = original(source)
                started.set()
                self.assertTrue(release.wait(2))
                return value
            with patch.object(cache.tifffile, 'imread', side_effect=slow):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(cache.cached_tiff_array, path)
                    self.assertTrue(started.wait(2))
                    replacement.replace(path)
                    release.set()
                    with self.assertRaisesRegex(RuntimeError, 'changed during decode'):
                        future.result(timeout=2)
            self.assertEqual(cache.cache_stats()['items'], 0)
            self.assertEqual(int(cache.cached_tiff_array(path)[0, 0, 0]), 2)

    def test_oversized_readonly_result_avoids_extra_full_frame_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.zeros((12, 16, 3), np.uint16), photometric='rgb')
            decoded = np.ones((12, 16, 3), np.uint16)
            with patch.object(cache, '_budget', return_value=100), \
                 patch.object(cache.tifffile, 'imread', return_value=decoded):
                result = cache.cached_tiff_array(path, copy=False)
            self.assertIs(result, decoded)
            self.assertFalse(result.flags.writeable)
            self.assertEqual(cache.cache_stats()['items'], 0)
            self.assertEqual(cache.cache_stats()['bytes'], 0)

    def test_memory_pressure_trims_retained_frame_even_on_hit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'source.tif'
            tifffile.imwrite(path, np.full((32, 48, 3), 73, np.uint16), photometric='rgb')
            with patch.object(cache, '_budget', return_value=1 << 20):
                self.assertEqual(int(cache.cached_tiff_array(path, copy=False)[0, 0, 0]), 73)
            self.assertEqual(cache.cache_stats()['items'], 1)
            with patch.object(cache, '_budget', return_value=100):
                self.assertEqual(int(cache.cached_tiff_array(path, copy=False)[0, 0, 0]), 73)
            self.assertEqual(cache.cache_stats()['items'], 0)
            self.assertEqual(cache.cache_stats()['bytes'], 0)
            self.assertEqual(cache.cache_stats()['evictions'], 1)


if __name__ == '__main__':
    unittest.main()
