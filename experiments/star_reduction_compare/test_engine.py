import unittest
import warnings
import threading
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from astropy.io import fits
from PIL import ImageCms
import tifffile
from experiments.star_reduction_compare.engine import Comparison, LazyFitsPair, midtones, read_rgb, reduce_local, reduce_siril_preview, reduce_strong_preview, render_reduced_viewport, render_strong_components, blend_strong_components, prepare_siril_preview_curve, blend_siril_preview_curve, write_reduced_tiff, stream_preview_levels


class ReductionTests(unittest.TestCase):
    def test_export_read_ahead_is_bit_exact_with_short_final_strip_and_closes(self):
        rng=np.random.default_rng(503)
        height,width=12,22975  # Existing writer uses 11 rows, then a 1-row tail.
        background=rng.uniform(.02,.45,(3,height,width)).astype(np.float32)
        stars=rng.uniform(-.05,.3,(3,height,width)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            stars_path=root/'stars.fit';background_path=root/'background.fit'
            fits.writeto(stars_path,stars)
            fits.writeto(background_path,background)
            pair=LazyFitsPair(stars_path,background_path)
            stamps=pair.stamps
            profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            try:
                progress=[]
                for use_pipeline in (False,True):
                    path=root/f'{use_pipeline}.tif'
                    updates=[]
                    write_reduced_tiff(path,pair.original,pair.background,.9242424242,
                                       'siril',profile,lambda done,total:updates.append(done),
                                       pipeline_reads=use_pipeline)
                    progress.append(updates)
                    with tifffile.TiffFile(path) as tf:
                        self.assertEqual(tf.pages[0].rowsperstrip,11)
                        self.assertEqual(tf.pages[0].tags[34675].value,profile)
                        self.assertEqual(tf.pages[0].dtype,np.dtype('uint16'))
                np.testing.assert_array_equal(tifffile.imread(root/'False.tif'),
                                              tifffile.imread(root/'True.tif'))
                self.assertEqual(progress[0],progress[1])
                def fail_progress(*_):
                    raise RuntimeError('progress stop')
                with self.assertRaisesRegex(RuntimeError,'progress stop'):
                    write_reduced_tiff(root/'fail.tif',pair.original,pair.background,.92,
                                       'siril',progress=fail_progress,pipeline_reads=True)
                self.assertFalse(any(thread.name.startswith(('star-preview-fits-reader',
                                   'star-preview-second-fits')) and thread.is_alive()
                                   for thread in threading.enumerate()))
                pair.validate()
                self.assertEqual(pair.stamps,stamps)
            finally:
                pair.close()

    def test_strong_positive_cache_keeps_exact_zero_separate(self):
        import itertools
        rng=np.random.default_rng(1203)
        background=rng.uniform(.08,.3,(401,513,3)).astype(np.float32)
        original=np.clip(background+rng.uniform(0,.5,background.shape),0,1)
        original[:20,:20]=.02  # O<B: B+positive cannot reconstruct exact 0%.
        size=(119,81)
        old=render_strong_components(original,background,size)
        compact=render_strong_components(original,background,size,include_original=False)
        self.assertIsNone(compact[0])
        for amount in (.01,.55,.95,1):
            np.testing.assert_array_equal(blend_strong_components(compact,amount),
                                          blend_strong_components(old,amount))
        with self.assertRaisesRegex(ValueError,'原像素原图'):
            blend_strong_components(compact,0)
        zero=render_reduced_viewport(original,background,0,'strong',size)
        np.testing.assert_array_equal(zero,blend_strong_components(old,0))
        np.testing.assert_array_equal(blend_strong_components(compact,.55),
                                      blend_strong_components(old,.55))
        ticks=itertools.count(1)
        bands=[]
        with patch('experiments.star_reduction_compare.engine.time.monotonic',side_effect=lambda:next(ticks)*.3):
            same=render_strong_components(original,background,size,include_original=False,
                                          partial=lambda begin,end,pixels:bands.append((begin,end,pixels)))
        self.assertGreater(len(bands),1)
        self.assertEqual(bands[0][0],0)
        self.assertEqual(bands[-1][1],size[1])
        for previous,current in zip(bands,bands[1:]):
            self.assertEqual(previous[1],current[0])
        np.testing.assert_array_equal(np.concatenate([band for _,_,band in bands]),
                                      np.concatenate(same[1:],axis=2))

    def test_native_area_siril_anchors_preserve_exact_and_export_independence(self):
        import cv2
        yy,xx=np.mgrid[:401,:513]
        background=np.full((401,513,3),.12,np.float32)
        original=background+(.83*np.exp(-((xx-201)**2+(yy-123)**2)/20))[...,None]
        original=np.broadcast_to(original,background.shape).copy()
        original[240:244,220:224]=.94
        original[0,0]=.04  # A negative mask residual exercises guarded fallback.
        anchors={}
        exact=render_reduced_viewport(original,background,.55,'siril',(119,81),
                                      outer_anchors_out=anchors)
        baseline=render_reduced_viewport(original,background,.55,'siril',(119,81))
        np.testing.assert_array_equal(exact,baseline)
        self.assertEqual(set(anchors),{'zero','full'})
        np.testing.assert_array_equal(
            np.rint(np.clip(anchors['zero'],0,1)*255).astype(np.uint8),
            np.rint(cv2.resize(original,(119,81),interpolation=cv2.INTER_AREA)*255).astype(np.uint8))
        np.testing.assert_array_equal(
            np.rint(np.clip(anchors['full'],0,1)*255).astype(np.uint8),
            render_reduced_viewport(original,background,1,'siril',(119,81)))
        prepared=prepare_siril_preview_curve(anchors['zero'],exact.astype(np.float32)/255,
                                             anchors['full'],.55)
        for amount in (0,.55,.75,.92,.98,1):
            quick=blend_siril_preview_curve(prepared,amount)
            target=render_reduced_viewport(original,background,amount,'siril',(119,81))
            difference=np.abs(quick.astype(np.int16)-target.astype(np.int16))
            self.assertLessEqual(int(difference.max()),2)
            self.assertTrue(np.isfinite(quick).all())
        cancelled=threading.Event();cancelled.set()
        empty={}
        self.assertIsNone(render_reduced_viewport(original,background,.55,'siril',(119,81),
                                                  outer_anchors_out=empty,cancelled=cancelled.is_set))
        self.assertFalse(empty)

    def test_progressive_exact_bands_match_final_viewport(self):
        import itertools
        rng=np.random.default_rng(310)
        original=rng.uniform(.02,.98,(401,513,3)).astype(np.float32)
        background=original*rng.uniform(.1,.7,original.shape).astype(np.float32)
        ticks=itertools.count(1)
        bands=[]
        with patch('experiments.star_reduction_compare.engine.time.monotonic',side_effect=lambda:next(ticks)*.3):
            exact=render_reduced_viewport(original,background,.92,'siril',(119,81),
                                          partial=lambda begin,end,pixels:bands.append((begin,end,pixels)))
        self.assertGreater(len(bands),1)
        self.assertEqual(bands[0][0],0)
        self.assertEqual(bands[-1][1],exact.shape[0])
        for previous,current in zip(bands,bands[1:]):
            self.assertEqual(previous[1],current[0])
        np.testing.assert_array_equal(np.concatenate([band for _,_,band in bands],axis=0),exact)

    def test_native_partial_fits_columns_match_astropy_and_cancel_cleanly(self):
        rng = np.random.default_rng(221)
        stars = rng.uniform(-.1, .3, (3, 37, 73)).astype(np.float32)
        background = rng.uniform(.1, .8, (3, 37, 73)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fits.writeto(root/'stars.fit', stars)
            fits.writeto(root/'background.fit', background)
            pair = LazyFitsPair(root/'stars.fit', root/'background.fit')
            try:
                self.assertTrue(all(offset is not None for offset in pair.raw_offsets))
                for x0,x1 in ((0,1),(1,7),(31,47),(72,73),(0,73)):
                    for y0,y1 in ((0,1),(0,17),(17,37),(36,37)):
                        expected_b = np.clip(background[:,37-y1:37-y0,x0:x1].transpose(1,2,0)[::-1],0,1)
                        expected_o = np.clip(stars[:,37-y1:37-y0,x0:x1].transpose(1,2,0)[::-1]+expected_b,0,1)
                        np.testing.assert_array_equal(pair.read('original',y0,y1,x0,x1), expected_o)
                        np.testing.assert_array_equal(pair.read('background',y0,y1,x0,x1), expected_b)

                class Region:
                    def __init__(self, source):
                        self.source=source
                        self.shape=(37,16,3)
                        self.ndim=3
                    def __getitem__(self, rows):
                        return self.source[rows,31:47]
                original, starless = Region(pair.original), Region(pair.background)
                expected = render_reduced_viewport(original,starless,.92,'siril',(9,25))
                actual = render_reduced_viewport(original,starless,.92,'siril',(9,25),pipeline_reads=True)
                np.testing.assert_array_equal(actual,expected)
                cancelled=threading.Event()
                result=render_reduced_viewport(original,starless,.92,'siril',(9,25),
                                               pipeline_reads=True,progress=lambda *_:cancelled.set(),
                                               cancelled=cancelled.is_set)
                self.assertIsNone(result)
                self.assertFalse(any(t.name.startswith(('star-preview-fits-reader','star-preview-second-fits'))
                                     and t.is_alive() for t in threading.enumerate()))
            finally:
                pair.close()

    def test_bounded_pipeline_matches_exact_fit_and_stops_on_cancel(self):
        rng = np.random.default_rng(20261020)
        original = rng.uniform(.05, 1, (401, 513, 3)).astype(np.float32)
        background = original * rng.uniform(.05, .8, original.shape).astype(np.float32)
        for method in ('siril', 'strong'):
            expected = render_reduced_viewport(original, background, .92, method, (119, 81))
            actual = render_reduced_viewport(original, background, .92, method, (119, 81), pipeline_reads=True)
            np.testing.assert_array_equal(actual, expected)
        expected_components = render_strong_components(original, background, (119, 81))
        actual_components = render_strong_components(original, background, (119, 81), pipeline_reads=True)
        for expected, actual in zip(expected_components, actual_components):
            np.testing.assert_array_equal(actual, expected)
        cancelled = threading.Event()
        result = render_reduced_viewport(
            original, background, .92, 'siril', (119, 81), pipeline_reads=True,
            progress=lambda *_: cancelled.set(), cancelled=cancelled.is_set)
        self.assertIsNone(result)
        self.assertFalse(any(t.name.startswith(('star-preview-fits-reader', 'star-preview-second-fits')) and t.is_alive()
                             for t in threading.enumerate()))

    def test_bounded_pipeline_propagates_reader_error(self):
        class BrokenRows:
            def __init__(self, pixels):
                self.pixels = pixels
                self.shape = pixels.shape
                self.ndim = 3
                self.calls = 0

            def __getitem__(self, key):
                self.calls += 1
                if self.calls == 2:
                    raise ValueError('输入 FITS 已变化，请重新导入')
                return self.pixels[key]

        pixels = np.full((256, 128, 3), .3, np.float32)
        with self.assertRaisesRegex(ValueError, '输入 FITS 已变化'):
            render_reduced_viewport(BrokenRows(pixels), pixels, .92, 'siril', (64, 128),
                                    pipeline_reads=True)
        self.assertFalse(any(t.name.startswith(('star-preview-fits-reader', 'star-preview-second-fits')) and t.is_alive()
                             for t in threading.enumerate()))

    def test_bounded_pipeline_releases_lazy_fits_reader_handles(self):
        class Region:
            def __init__(self, source):
                self.source = source
                self.shape = source.shape
                self.ndim = 3

            def __getitem__(self, rows):
                return self.source[rows, :]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stars = np.full((3, 256, 128), .1, np.float32)
            background = np.full((3, 256, 128), .2, np.float32)
            fits.writeto(root/'stars.fit', stars)
            fits.writeto(root/'background.fit', background)
            pair = LazyFitsPair(root/'stars.fit', root/'background.fit')
            try:
                threads = set()
                native_rows = pair._rows
                def observed_rows(*args):
                    threads.add(threading.current_thread().name)
                    return native_rows(*args)
                with patch.object(pair, '_rows', side_effect=observed_rows):
                    rendered = render_reduced_viewport(
                        Region(pair.original), Region(pair.background), .9, 'siril', (64, 128),
                        pipeline_reads=True)
                self.assertEqual(rendered.shape, (128, 64, 3))
                self.assertTrue(any(name.startswith('star-preview-second-fits') for name in threads))
                self.assertFalse(pair.states)
                def broken_rows(*args):
                    if Path(args[2].name).name == 'background.fit':
                        raise OSError('第二源读取失败')
                    return native_rows(*args)
                with patch.object(pair, '_rows', side_effect=broken_rows):
                    with self.assertRaisesRegex(OSError, '第二源读取失败'):
                        render_reduced_viewport(
                            Region(pair.original), Region(pair.background), .9, 'siril', (64, 128),
                            pipeline_reads=True)
                self.assertFalse(pair.states)
                cancelled = threading.Event()
                stopped = render_reduced_viewport(
                    Region(pair.original), Region(pair.background), .9, 'siril', (64, 128),
                    pipeline_reads=True, progress=lambda *_: cancelled.set(),
                    cancelled=cancelled.is_set)
                self.assertIsNone(stopped)
                self.assertFalse(pair.states)
                self.assertFalse(any(t.name.startswith(('star-preview-fits-reader', 'star-preview-second-fits'))
                                     and t.is_alive() for t in threading.enumerate()))
            finally:
                pair.close()

    def test_strong_area_components_match_native_transform_at_multiple_strengths(self):
        rng = np.random.default_rng(184)
        original = rng.uniform(0, 1, (131, 207, 3)).astype(np.float32)
        background = rng.uniform(0, 1, original.shape).astype(np.float32)
        original[1:4, 5:8] = 1  # Saturated cores and original < background both matter.
        original[20:23, 11:14] = 0
        components = render_strong_components(original, background, (81, 53))
        for amount in (0, .55, .92, .95, 1):
            expected = render_reduced_viewport(original, background, amount, 'strong', (81, 53))
            actual = blend_strong_components(components, amount)
            self.assertLessEqual(int(np.abs(actual.astype(np.int16)-expected.astype(np.int16)).max()), 1)

    def test_fit_preview_transforms_full_pixels_before_area_reduction(self):
        import cv2
        rng = np.random.default_rng(92)
        original = rng.uniform(.05, 1, (512, 1024, 3)).astype(np.float32)
        original[100:105, 100:105] = 1
        background = original * rng.uniform(.05, .8, original.shape).astype(np.float32)
        for amount in (.92, .95):
            actual = render_reduced_viewport(original, background, amount, 'siril', (99, 49))
            full = reduce_siril_preview(original, background, amount)
            expected = np.rint(cv2.resize(full, (99, 49), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
            np.testing.assert_array_equal(actual, expected)
            fake = reduce_siril_preview(cv2.resize(original, (99, 49), interpolation=cv2.INTER_AREA),
                                        cv2.resize(background, (99, 49), interpolation=cv2.INTER_AREA), amount)
            self.assertGreater(int(np.max(np.abs(expected.astype(np.int16) - np.rint(fake*255).astype(np.int16)))), 20)

    def test_streamed_scaled_fits_matches_existing_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = np.arange(3 * 28 * 32, dtype=np.int16).reshape(3, 28, 32)
            raw[0, 3, 4] = -32768
            for name, offset in (('stars.fit', 0), ('background.fit', 100)):
                hdu = fits.PrimaryHDU(raw + offset)
                hdu.header['BSCALE'] = 0.0002
                hdu.header['BZERO'] = 0.1
                hdu.header['BLANK'] = int(-32768 + offset)
                hdu.writeto(root / name)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='invalid value encountered in cast', category=RuntimeWarning)
                expected = Comparison(root / 'stars.fit', root / 'small', starless_source=root / 'background.fit').prepare_pair()
                with patch('experiments.star_reduction_compare.engine.STREAM_PAIR_PIXELS', 0):
                    streamed = Comparison(root / 'stars.fit', root / 'streamed', starless_source=root / 'background.fit').prepare_pair()
            np.testing.assert_array_equal(streamed[0][:], expected[0])
            np.testing.assert_array_equal(streamed[1][:], expected[1])
            self.assertEqual(streamed[0].pair.raw_offsets, (None,None))
            np.testing.assert_array_equal(streamed[0][3:19,5:17], expected[0][3:19,5:17])
            np.testing.assert_array_equal(streamed[1][3:19,5:17], expected[1][3:19,5:17])
            streamed[0].pair.close()
            del streamed
            import gc
            gc.collect()

    def test_streamed_fits_pair_preserves_float_values_and_pyramid(self):
        rng = np.random.default_rng(19)
        background = rng.uniform(-.05, 1.05, (3, 1630, 512)).astype(np.float32)
        stars = rng.uniform(-.1, .5, background.shape).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fits.writeto(root/'stars.fit', stars)
            fits.writeto(root/'background.fit', background)
            before = ((root/'stars.fit').read_bytes(), (root/'background.fit').read_bytes())
            expected = Comparison(root/'stars.fit', root/'small', starless_source=root/'background.fit').prepare_pair()
            with patch('experiments.star_reduction_compare.engine.STREAM_PAIR_PIXELS', 0):
                engine = Comparison(root/'stars.fit', root/'large', starless_source=root/'background.fit')
                original, starless, profile = engine.prepare_pair()
            self.assertTrue(engine.streamed)
            self.assertEqual(profile, expected[2])
            np.testing.assert_array_equal(original[:], expected[0])
            np.testing.assert_array_equal(starless[:], expected[1])
            levels = stream_preview_levels(original, starless, root/'large')
            self.assertEqual(levels[0][0].shape, original.shape)
            self.assertEqual(levels[1][0].shape, (815, 256, 3))
            self.assertEqual(before, ((root/'stars.fit').read_bytes(), (root/'background.fit').read_bytes()))
            original.pair.close()
            del levels, original, starless
            import gc
            gc.collect()

    def test_lazy_pair_rejects_changed_source_without_changing_existing_pixels(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fits.writeto(root/'stars.fit', np.full((3, 8, 9), .2, np.float32))
            fits.writeto(root/'background.fit', np.full((3, 8, 9), .3, np.float32))
            with patch('experiments.star_reduction_compare.engine.STREAM_PAIR_PIXELS', 0):
                original, background, _ = Comparison(
                    root/'stars.fit', root/'session', starless_source=root/'background.fit').prepare_pair()
            existing = original[:].copy()
            stat = (root/'stars.fit').stat()
            os.utime(root/'stars.fit', ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
            with self.assertRaisesRegex(ValueError, '重新导入'):
                _ = original[:1]
            np.testing.assert_array_equal(existing, np.full((8,9,3), .5, np.float32))
            original.pair.close()

    def test_fused_siril_formula_falls_back_with_at_most_one_16bit_lsb(self):
        rng = np.random.default_rng(20261019)
        original = rng.uniform(0, 1, (96, 800, 3)).astype(np.float32)
        background = original * rng.uniform(0, 1, original.shape).astype(np.float32)
        original[0, 0] = 1
        for amount in (0, .92424242, 1):
            fused = reduce_siril_preview(original, background, amount)
            with patch('experiments.star_reduction_compare.engine._numexpr', None):
                fallback = reduce_siril_preview(original, background, amount)
            before = np.rint(fused*65535).astype(np.int32)
            after = np.rint(fallback*65535).astype(np.int32)
            self.assertLessEqual(int(np.abs(before-after).max()), 1)
            np.testing.assert_array_equal(fused[0, 0], original[0, 0])

    def test_tiled_full_resolution_siril_formula_and_icc(self):
        rng = np.random.default_rng(20261018)
        original = rng.uniform(0, 1, (520, 512, 3)).astype(np.float32)
        starless = original * rng.uniform(.05, .9, (520, 512, 3)).astype(np.float32)
        original[0, 0] = 1
        original[511, 1] = 0
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        with tempfile.TemporaryDirectory() as folder:
            for amount in (0, .55, 1):
                path = Path(folder) / f'{amount}.tif'
                write_reduced_tiff(path, original, starless, amount, 'siril', profile)
                with tifffile.TiffFile(path) as tf:
                    actual = tf.asarray()
                    self.assertEqual(tf.pages[0].tags[34675].value, profile)
                self.assertEqual(actual.shape, original.shape)
                self.assertEqual(actual.dtype, np.uint16)
                expected = np.rint(reduce_siril_preview(original, starless, amount) * 65535).astype(np.uint16)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(np.isfinite(actual[510:514]).all())

    def test_siril_fits_pair_reconstructs_original_without_starnet(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            background = np.full((3, 24, 32), 0.18, np.float32)
            background[:, 10:14, 12:18] = 0.22
            star_mask = np.zeros_like(background)
            star_mask[:, 11:13, 13:17] = 0.5
            star_mask[:, 10, 12:18] = -0.02
            stars_path, starless_path = root/'stars.fit', root/'starless.fit'
            fits.writeto(stars_path, star_mask)
            fits.writeto(starless_path, background)
            stars_hash, starless_hash = stars_path.read_bytes(), starless_path.read_bytes()
            engine = Comparison(stars_path, root/'work', starless_source=starless_path)
            original, starless, profile = engine.prepare()
            np.testing.assert_allclose(original, np.flip((background + star_mask).transpose(1, 2, 0), axis=0))
            np.testing.assert_allclose(starless, np.flip(background.transpose(1, 2, 0), axis=0))
            self.assertIsNone(profile)
            self.assertEqual(stars_path.read_bytes(), stars_hash)
            self.assertEqual(starless_path.read_bytes(), starless_hash)
            self.assertFalse((root/'work'/'original.fits').exists())
            self.assertEqual(read_rgb(root/'work'/'input.tif')[0].shape, (24, 32, 3))

    def test_pair_rejects_mismatched_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fits.writeto(root/'stars.fit', np.zeros((3, 24, 32), np.float32))
            fits.writeto(root/'starless.fit', np.zeros((3, 23, 32), np.float32))
            engine = Comparison(root/'stars.fit', root/'work', starless_source=root/'starless.fit')
            with self.assertRaisesRegex(ValueError, '尺寸'):
                engine.prepare()

    def test_siril_preserves_highlights_and_bounds(self):
        background=np.full((20,30,3),.12,np.float32)
        original=np.random.default_rng(41).uniform(.12,1,(20,30,3)).astype(np.float32)
        original[0,0]=1
        mild=reduce_siril_preview(original,background,.3)
        strong=reduce_siril_preview(original,background,.8)
        self.assertTrue(np.all(strong>=background-1e-6))
        self.assertTrue(np.all(strong<=mild+1e-6) and np.all(mild<=original+1e-6))
        np.testing.assert_array_equal(strong[0,0],original[0,0])
        np.testing.assert_array_equal(reduce_siril_preview(original,background,0),original)
    def test_identity(self):
        original=np.random.default_rng(5).random((20,30,3),dtype=np.float32)
        np.testing.assert_array_equal(reduce_local(original,original*.7,0),original)
        np.testing.assert_allclose(midtones(original,.5),original,atol=1e-7)

    def test_strong_endpoints_and_full_resolution_export(self):
        original=np.array([[[.08,.85,1.], [.1,.2,.3]],
                           [[.9,.35,.45], [.24,.64,.18]]],np.float32)
        background=np.array([[[.12,.12,.12], [.3,.1,.4]],
                             [[.2,.5,.2], [.1,.3,.25]]],np.float32)
        np.testing.assert_array_equal(reduce_strong_preview(original,background,0),original)
        np.testing.assert_array_equal(reduce_strong_preview(original,background,1),background)
        amount=.92
        expected=np.clip(background+np.maximum(original-background,0)*(1-amount),0,1)
        np.testing.assert_allclose(reduce_strong_preview(original,background,amount),expected,atol=1e-7)
        self.assertLess(expected[0,0,2],.2)  # Saturated Siril core is attenuated.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            profile=b'unit-test-icc'
            for a,expected_pixels in ((0,original),(.92,expected),(1,background)):
                path=root/f'strong-{a}.tif'
                write_reduced_tiff(path,original,background,a,'strong',profile)
                with tifffile.TiffFile(path) as tf:
                    self.assertEqual(tf.pages[0].tags[34675].value,profile)
                    actual=tf.asarray()
                self.assertEqual(actual.dtype,np.uint16)
                np.testing.assert_array_equal(actual,np.rint(expected_pixels*65535).astype(np.uint16))

    def test_monotonic_background_and_color(self):
        base=np.full((30,40,3),.13,np.float32)
        stars=np.random.default_rng(4).uniform(.01,.6,(30,40,3)).astype(np.float32)
        original=base+(1-base)*stars
        mild=reduce_local(original,base,.3)
        strong=reduce_local(original,base,.8)
        self.assertTrue(np.all(strong>=base) and np.all(strong<=mild) and np.all(mild<=original))
        residual=(strong-base)/(1-base)
        gains=residual/stars
        np.testing.assert_allclose(gains[...,0],gains[...,1],atol=2e-6)
        np.testing.assert_array_equal(reduce_local(base,base,1),base)

    def test_white_and_black_finite(self):
        for value in (0.,1.):
            original=np.full((3,4,3),value,np.float32)
            result=reduce_local(original,original*.8,1)
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue(np.all(result>=0) and np.all(result<=1))

if __name__=='__main__':unittest.main()
