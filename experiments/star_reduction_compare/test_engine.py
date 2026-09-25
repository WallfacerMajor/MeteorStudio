import unittest
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from engine import Comparison, midtones, read_rgb, reduce_local, reduce_siril_preview


class ReductionTests(unittest.TestCase):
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
