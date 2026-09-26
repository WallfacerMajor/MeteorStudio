import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
from starpoint_bridge import bridge

def synthetic(folder):
    rng = np.random.default_rng(491)
    a = np.zeros((800,1200),np.float32) + 12
    coords = rng.uniform([50,50],[1140,720],(220,2))
    for (x,y), brightness in zip(coords,rng.uniform(70,235,220)):
        cv2.circle(a,(round(x),round(y)),1,float(brightness),-1)
    a = cv2.GaussianBlur(a,(0,0),1.4)
    a += rng.normal(0,.6,a.shape)
    a = np.uint8(np.clip(a,0,255))
    m = cv2.getRotationMatrix2D((600,400), 2.2, 1)
    m[:,2] += [12,8]
    b = cv2.warpAffine(a,m,(1200,800),borderValue=12)
    paths = [folder/'a.png',folder/'b.png']
    Image.fromarray(a).save(paths[0]); Image.fromarray(b).save(paths[1])
    return paths, coords, m

class Tests(unittest.TestCase):
    def test_sparse_trailed_stars_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'stars.lst'
            path.write_text('\n'.join(['0 0 0 0 0 10 10 25 2 0 0 0 0 0 0 0']*3))
            self.assertIn('拖线',bridge.sparse_star_warning(path,7))
            self.assertIsNone(bridge.sparse_star_warning(path,80))

    def test_ptgui_export_requires_integer_pixel_coordinates(self):
        data={'project':{'imagegroups':[{'images':[{'filename':'a.ARW'}]}]}}
        point={'t':0,'0':[0,0,3542.732,14.125],'1':[1,0,60.9,80.2]}
        new=bridge.append_points(data,[Path('a.ARW')],[point])
        cp=new['project']['controlpoints'][0]
        self.assertEqual(cp['0'],[0,0,3543,14])
        self.assertTrue(all(type(v) is int for s in ('0','1') for v in cp[s]))
        self.assertEqual(point['0'][2],3542.732)

    def test_arw_geometry_mismatch_stops_export(self):
        data={'project':{'imagegroups':[{'size':[7008,4672]}]}}
        detected={0:(None,None,dict(width=7028,height=4688))}
        with self.assertRaisesRegex(ValueError,'不一致'):
            bridge.validate_raw_geometry(data,[Path('a.ARW')],detected)
        data['project']['imagegroups'][0]['size']=[7028,4688]
        bridge.validate_raw_geometry(data,[Path('a.ARW')],detected)

    def test_arw_uses_unrotated_uncropped_full_resolution(self):
        from unittest.mock import MagicMock
        from types import SimpleNamespace
        raw=MagicMock()
        raw.sizes=SimpleNamespace(width=120,height=80,flip=6)
        raw.postprocess.return_value=np.zeros((80,120,3),dtype=np.uint16)
        raw.__enter__.return_value=raw
        with tempfile.TemporaryDirectory() as d, patch('starpoint_bridge.bridge.rawpy.imread',return_value=raw):
            dims=bridge.make_proxy(Path('portrait.ARW'),Path(d)/'proxy.png')
        self.assertEqual((dims['width'],dims['height']),(120,80))
        self.assertEqual(dims['raw_flip'],6)
        self.assertEqual(raw.postprocess.call_args.kwargs['user_flip'],0)
        self.assertFalse(raw.postprocess.call_args.kwargs['half_size'])

    def test_siril_display_coordinates_are_not_flipped(self):
        from starpoint_bridge import meteor_helpers
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            proxy = folder / 'proxy.png'
            Image.new('L', (120, 80)).save(proxy)
            rows = ['0 0 0 0 0 %s %s 2 2 0 0 0 1 0 0 0' % xy
                    for xy in [(10.5, 20.5), (30.5, 40.5), (50.5, 60.5), ('nan', 1)]]
            (folder / 'test_stars.lst').write_text('\n'.join(rows))
            with patch('starpoint_bridge.meteor_helpers._run_cancellable_process', return_value=(0, '')):
                points, _ = meteor_helpers.siril_find_stars(Path('siril'), proxy, folder, 'test')
            np.testing.assert_allclose(points, [[10,20], [30,40], [50,60]])

    def test_coordinate_scale_is_per_axis_and_pixel_center(self):
        p = bridge.full_coordinates([[0,0],[9,9]],dict(width=20,height=30,pw=10,ph=10))
        np.testing.assert_allclose(p,[[.5,1],[18.5,28]])

    def test_preserves_original_settings_and_existing_points(self):
        old = {'t':1,'0':[0,0,1,2],'1':[0,0,3,4]}
        data = {'project':{'imagegroups':[{'images':[{'filename':'a.png'}]}],
                'controlpoints':[old],'globallenses':[{'custom':42}]},'unknown':[1,2]}
        snapshot = copy.deepcopy(data)
        new = bridge.append_points(data,[Path('a.png')],[old,{'t':0,'0':[0,0,5,6],'1':[1,0,7,8]}])
        self.assertEqual(data,snapshot)
        self.assertEqual(len(new['project']['controlpoints']),2)
        self.assertEqual(new['project']['globallenses'],data['project']['globallenses'])
        self.assertEqual(new['unknown'],[1,2])

    def test_rejects_hdr(self):
        with self.assertRaisesRegex(ValueError,'HDR'):
            bridge.project_images({'project':{'imagegroups':[{'images':[{},{}]}]}},Path('.'))

    def test_exif_orientation_does_not_silently_rotate(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'input.jpg'; out=Path(directory)/'proxy.png'
            exif=Image.Exif(); exif[274]=6
            Image.new('RGB',(120,80)).save(p,exif=exif)
            h=bridge.digest(p)
            with self.assertRaisesRegex(ValueError,'EXIF'):
                bridge.make_proxy(p,out)
            self.assertEqual(bridge.digest(p),h)

    def test_no_siril_points_no_exported_sift_points(self):
        rng=np.random.default_rng(5)
        a=rng.uniform(30,700,(30,2)).astype(np.float32)
        proposals=[(p,p+10) for p in a]
        with patch('starpoint_bridge.bridge.match_star_pairs',return_value=(proposals,0)), patch('starpoint_bridge.star_geometry.match_geometry',side_effect=ValueError('test SIFT fallback')):
            with self.assertRaises(ValueError):
                bridge.centroid_matches(None,None,a,a+1000,dict(pw=1000,ph=1000))

    def test_synthetic_match_is_centroid_only(self):
        rng=np.random.default_rng(6)
        a=rng.uniform(30,700,(80,2)).astype(np.float32)
        b=a+[12,8]
        b=b.astype(np.float32)
        proposals=[(p,p+[12,8]) for p in a[:40]]
        with patch('starpoint_bridge.bridge.match_star_pairs',return_value=(proposals,0)):
            pairs,error=bridge.centroid_matches(None,None,a,b,dict(pw=1000,ph=1000))
        self.assertGreaterEqual(len(pairs),8)
        for x,y in pairs:
            self.assertTrue(any(np.array_equal(x,p) for p in a))
            np.testing.assert_allclose(y-x,[12,8],atol=.001)

    def test_output_rejects_input_directory(self):
        with tempfile.TemporaryDirectory() as d:
            paths,_,_=synthetic(Path(d))
            with self.assertRaisesRegex(ValueError,'目录之外'):
                bridge.run(paths,None,d,'missing')

    def test_rejects_collapsed_homography(self):
        from starpoint_bridge.star_geometry import sane_transform
        a=np.float32([[0,0],[1000,0],[1000,1000],[0,1000]])
        self.assertFalse(sane_transform(np.array([[0,0,50],[0,0,50],[0,0,1.]]),a,a))

    def test_unrelated_star_fields_do_not_match(self):
        from starpoint_bridge.star_geometry import match_geometry
        rng=np.random.default_rng(194)
        a=rng.uniform(0,1000,(150,2)).astype(np.float32)
        b=rng.uniform(0,1000,(150,2)).astype(np.float32)
        with self.assertRaises(ValueError):
            match_geometry(None,None,a,b,dict(pw=1000,ph=1000))

if __name__=='__main__':
    unittest.main()
