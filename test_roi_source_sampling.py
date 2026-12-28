"""Exact ROI output using remote, read-only source patches."""
import unittest
import cv2
import numpy as np
from meteor_composer_core import (
    Stroke, auto_optimized_stroke, compose_meteor_sources, transformed_object_crop,
)

class RemoteSourceRoiTests(unittest.TestCase):
    def test_fixed_write_roi_uses_full_meteor_fitting_context(self):
        w,h=700,420
        yy,xx=np.mgrid[:h,:w]
        base=np.stack((20+xx//40, 24+yy//24, 28+xx//70),axis=-1).astype(np.uint8)
        source=base.copy()
        cv2.line(source,(180,180),(450,245),(210,185,225),3)
        strokes=[
            Stroke([(180/(w-1),180/(h-1)),(450/(w-1),245/(h-1))],18,20,
                   group_id='long'),
            Stroke([(300/(w-1),209/(h-1)),(335/(w-1),217/(h-1))],12,8,
                   group_id='short'),
        ]
        settings=(True,True,15,25,'add',True,100,70,True)
        full,_=compose_meteor_sources(source,source,base,strokes,*settings)
        # The write box cuts through the long meteor. Its sky statistics and
        # signal gate must still be evaluated from that whole meteor.
        x0,y0,x1,y1=275,165,380,275
        cropped=base[y0:y1,x0:x1]
        local,_=compose_meteor_sources(
            source,source,cropped,strokes,*settings,background=cropped,
            canvas_origin=(x0,y0),context_base=base,
        )
        np.testing.assert_array_equal(local,full[y0:y1,x0:x1])

    def test_roi_matches_full_composite_for_modes_dtype_overlap_erase_and_boundary(self):
        for dtype in (np.uint8,np.uint16):
            for mode in ('natural','screen','add'):
                for near_edge in (False,True):
                    with self.subTest(dtype=dtype,mode=mode,near_edge=near_edge):
                        w,h=1000,600;unit=1 if dtype==np.uint8 else 257
                        base=np.random.default_rng(19).integers(10,23,(h,w,3),dtype=np.uint8).astype(dtype)*unit
                        aligned=base.copy();original=base.copy()
                        cv2.line(aligned,(110,240),(165,250),tuple(v*unit for v in (200,210,220)),3)
                        cv2.line(original,(825,150),(875,160),tuple(v*unit for v in (210,170,150)),3)
                        moved=Stroke([(110/(w-1),240/(h-1)),(165/(w-1),250/(h-1))],15,7,offset_x=840 if near_edge else 720,offset_y=-90)
                        overlap=Stroke([(825/(w-1),150/(h-1)),(875/(w-1),160/(h-1))],18,8,source_mode='original')
                        eraser=Stroke([(845/(w-1),150/(h-1)),(850/(w-1),153/(h-1))],5,2,erase=True)
                        strokes=[moved,overlap,eraser]
                        settings=(True,True,15,25,mode,True,100,70,True)
                        full,_=compose_meteor_sources(aligned,original,base,strokes,*settings)
                        bounds=[transformed_object_crop(base,auto_optimized_stroke(s),bounds_only=True)[3] for s in strokes if not s.erase]
                        x0=min(b[0] for b in bounds);y0=min(b[1] for b in bounds);x1=max(b[2] for b in bounds);y1=max(b[3] for b in bounds)
                        self.assertGreater(x0,700)  # remote original source stays outside the write ROI
                        saved_aligned=aligned.copy();saved_original=original.copy()
                        local,_=compose_meteor_sources(aligned,original,base[y0:y1,x0:x1],strokes,*settings,background=base[y0:y1,x0:x1],canvas_origin=(x0,y0))
                        np.testing.assert_array_equal(local,full[y0:y1,x0:x1])
                        np.testing.assert_array_equal(aligned,saved_aligned);np.testing.assert_array_equal(original,saved_original)
