"""SkySeg support-band and source proposal regressions."""
import unittest
import cv2
import numpy as np

from meteor_screening_core import screening_sky_support_valid, source_ridge_proposals


class ScreeningForegroundTests(unittest.TestCase):
    def test_sky_support_band_excludes_horizon_without_excluding_image_edges(self):
        mask=np.zeros((360,560),np.uint8)
        for x in range(560):
            mask[:round(200+12*np.sin(x/80)),x]=255
        distance=cv2.distanceTransform(mask,cv2.DIST_L2,5)
        self.assertFalse(screening_sky_support_valid(distance,(270,195),(295,193)))
        self.assertTrue(screening_sky_support_valid(distance,(270,175),(295,175)))
        self.assertTrue(screening_sky_support_valid(distance,(5,0),(8,70)))
        self.assertTrue(screening_sky_support_valid(distance,(0,45),(90,45)))

    def test_source_proposals_require_core_band_sky_even_when_centerline_is_inside(self):
        gray=np.full((360,560),30,np.float32)
        cv2.line(gray,(120,198),(400,198),90,1)
        sky=np.zeros(gray.shape,np.uint8);sky[:201]=255
        self.assertEqual(source_ridge_proposals(gray,np.full_like(gray,30),sky),[])


if __name__=='__main__':
    unittest.main()
