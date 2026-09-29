"""Foreground evidence and dynamic sky-support regressions."""
import unittest
import cv2
import numpy as np

from meteor_screening import (
    _refine_foreground_sky_mask, estimate_star_sky_mask,
    screening_sky_support_valid, source_ridge_proposals,
)


class ScreeningForegroundTests(unittest.TestCase):
    def test_current_daylight_is_not_overridden_by_gray_neighbor(self):
        current=np.full((360,560,3),(160,190,220),np.uint8)
        reference=np.full_like(current,(125,140,150))
        current[180:]=(70,100,30)
        reference[180:]=(60,80,25)
        cv2.line(current,(400,215),(545,220),(240,240,240),2)
        mask=estimate_star_sky_mask(current,reference)
        self.assertFalse(np.any(mask))

    def test_gray_white_daylight_does_not_require_blue_white_balance(self):
        current=np.full((360,560,3),(215,210,205),np.uint8)
        reference=np.full_like(current,(175,170,165))
        current[180:]=(65,70,45)
        reference[180:]=(45,50,30)
        self.assertFalse(np.any(estimate_star_sky_mask(current,reference)))

    def test_starless_clouds_keep_their_dynamic_sky(self):
        current=np.full((360,560,3),70,np.uint8)
        reference=np.full_like(current,65)
        current[220:]=15
        reference[220:]=15
        mask=estimate_star_sky_mask(current,reference)
        self.assertGreater(np.mean(mask[20:150]>0),.98)
        self.assertLess(np.mean(mask[270:]>0),.02)

    def test_projected_black_padding_is_not_a_horizon(self):
        rng = np.random.default_rng(29)
        height, width = 360, 560
        reference = np.zeros((height, width, 3), np.uint8)
        for x in range(width):
            top = round(65 + 22 * np.sin(x / 90))
            reference[top:300, x] = (32, 35, 39)
            reference[300:, x] = (14, 17, 12)
        for _ in range(1100):
            x = int(rng.integers(8, width - 8))
            y = int(rng.integers(100, 284))
            if np.any(reference[y, x]):
                cv2.circle(reference, (x, y), 1, (190, 198, 214), -1)
        mask = estimate_star_sky_mask(reference, reference)
        self.assertGreater(np.mean(mask[150:250] > 0), .95)
        self.assertLess(np.mean(mask[330:] > 0), .05)

    def test_ground_connected_light_painting_is_local_and_sky_trail_survives(self):
        reference=np.full((360,560,3),40,np.uint8)
        reference[220:]=12
        current=reference.copy()
        cv2.polylines(current,[np.array([(10,185),(60,205),(95,240),(125,270)])],False,(245,245,245),2)
        cv2.line(current,(300,100),(460,125),(240,240,240),2)
        coarse=np.zeros((360,560),np.uint8);coarse[:220]=255
        mask=_refine_foreground_sky_mask(current,reference,coarse)
        self.assertEqual(mask[186,11],0)
        self.assertEqual(mask[205,60],0)
        self.assertTrue(np.all(mask[95:130,290:470]>0))
        self.assertGreater(np.mean(mask>0),np.mean(coarse>0)*.90)

    def test_a_single_boundary_touch_cannot_erase_a_nearby_sky_trail_column(self):
        reference=np.full((360,560,3),40,np.uint8)
        current=reference.copy()
        cv2.line(current,(180,215),(240,224),(245,245,245),2)
        mask=np.zeros((360,560),np.uint8);mask[:220]=255
        refined=_refine_foreground_sky_mask(current,reference,mask)
        np.testing.assert_array_equal(refined,mask)

    def test_sky_hole_is_not_a_lower_column_horizon_or_deep_ground_anchor(self):
        reference=np.full((360,560,3),40,np.uint8)
        current=reference.copy()
        mask=np.zeros((360,560),np.uint8);mask[:220]=255
        mask[105:140,250:290]=0
        cv2.line(current,(235,100),(275,120),(245,245,245),2)
        refined=_refine_foreground_sky_mask(current,reference,mask)
        self.assertTrue(np.all(refined[200:218,250:290]>0))
        self.assertEqual(refined[120,270],0)
        self.assertEqual(refined[100,235],255)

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
