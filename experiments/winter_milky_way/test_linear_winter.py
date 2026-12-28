"""Focused invariants for the linear winter colour and background processing."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import tifffile

from experiments.winter_milky_way import linear_winter as winter


class LinearWinterTests(unittest.TestCase):
    def test_blue_continuum_rejects_relative_red_increase(self):
        image = np.empty((220, 300, 3), np.float32)
        image[:] = (.17, .20, .28)
        image[65:155, 95:205, 0] = .25
        self.assertFalse(np.any(winter._emission_guide(np.rint(image*65535).astype(np.uint16))))

        image[65:155, 95:205, 0] = .33
        guide = winter._emission_guide(np.rint(image*65535).astype(np.uint16))
        self.assertGreater(float(guide[65:155,95:205].max()), .01)

    def test_red_emission_region_can_reach_top_of_crop(self):
        image = np.empty((220, 300, 3), np.float32)
        image[:] = (.18, .20, .23)
        image[:33, 106:194, 0] = .32
        proxy = np.rint(image*65535).astype(np.uint16)
        ground = np.zeros((220,300), np.uint8)
        top = winter._emission_guide(proxy, ground)
        self.assertGreater(top[0, 150], .01)
        outside = winter._emission_guide(proxy, ground, ((.50, .81, .20, .12),))
        self.assertFalse(np.any(outside))

    def test_lp_monotonic_and_white_held(self):
        layers = np.zeros((1,4,5,3),np.uint16)
        layers[0,:,0] = winter._encode16(np.array([0,.25,.78,1])[:,None])
        layers[0,:,1] = winter._encode16(np.array([.12,.25,.12,0])[:,None])
        layers[0,3,3] = 65535
        zero = winter._render_pixels(layers,(0,0,0))[0]
        quarter = winter._render_pixels(layers,(.25,0,0))[0]
        full = winter._render_pixels(layers,(1,0,0))[0]
        np.testing.assert_array_less(zero[:3],quarter[:3])
        np.testing.assert_array_less(quarter[:3],full[:3])
        np.testing.assert_array_equal(full[-1],1)
        self.assertTrue(np.all(np.diff(winter._midtone(np.linspace(0,1,1000),.145))>=0))

    def test_global_surface_follows_bright_low_sky_without_ring(self):
        x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, .72, 21))
        gradient = .02 + .005*y + .025*((x+1)/2)**4*((y+1)/2)**5
        rgb = gradient[..., None]*np.array([1, .75, 2.2])
        coeff = winter._fit_background(x.ravel(), y.ravel(), rgb.reshape(-1, 3))
        domain = np.linspace(-1, 1, 151)
        rectangular = winter._background_surface(coeff, domain[None,:], domain[:,None])
        yy, xx = np.meshgrid(domain, domain, indexing="ij")
        points = winter._background_surface(coeff, xx.ravel(), yy.ravel()).reshape(rectangular.shape)
        np.testing.assert_allclose(rectangular, points, atol=3e-8)
        self.assertGreater(float(rectangular.min()), 0)
        residual = winter._background_surface(coeff, x.ravel(), y.ravel()) - rgb.reshape(-1,3)
        self.assertLess(float(np.quantile(abs(residual), .95)), .001)

    def test_apex_match_uses_far_focus_calibration(self):
        rows = []
        for aperture, focus, k1 in ((.970854, 1.15, -.6), (.970854, 10000, -.7), (2.0, 10000, -.2)):
            rows.append(f"""
              <entry st:CameraRawProfile="True" st:Make="SONY" st:Lens="Sigma target"
                 st:FocalLength="20" st:ApertureValue="{aperture}" st:FocusDistance="{focus}">
                <st:VignetteModel><data st:VignetteModelParam1="{k1}"
                  st:VignetteModelParam2=".04" st:VignetteModelParam3="-.02" /></st:VignetteModel>
              </entry>""")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "Sony Sigma - RAW.lcp"
            path.write_text('<x xmlns:st="http://ns.adobe.com/photoshop/1.0/camera-profile">'
                            + ''.join(rows) + '</x>', encoding="utf-8")
            _, profile = winter._raw_profile(path,
                {"model":"ILCE-7RM3","focal_mm":20,"f_number":1.4},"sigmatarget")
        self.assertEqual(profile["focus_distance"], 10000)
        self.assertAlmostEqual(profile["apex_aperture"], .970854)
        self.assertAlmostEqual(profile["coefficient"][0], -.7)
        self.assertGreater(profile["corner_gain"], 1)

    @staticmethod
    def _geometry(crop=(25,10,150,70)):
        root = Path(".")
        return winter.LinearWinterInputs(root, root, root, root, root, root, crop, (100,200), 24, {})

    def test_flat_origin_is_preserved_in_cropped_coordinates(self):
        inputs = self._geometry()
        sh, sw = inputs.sensor_shape
        x, y, _, _ = inputs.crop_xywh
        cx,cy = (sw-1)/2,(sh-1)/2
        self.assertEqual(winter._radius2(inputs,np.array([cy-y]),np.array([cx-x]))[0,0],0)
        profile = {"mode":"adobe-lcp","coefficient":[-1.450102,1.68635,-.758205]}
        image_origin = winter._flat_gain(inputs, profile, np.array([0]), np.array([0]))[0,0]
        r2 = ((x-cx)**2+(y-cy)**2)/(cx*cx+cy*cy)
        expected = 1/(1+sum(k*r2**i for i,k in enumerate(profile["coefficient"],1)))
        self.assertAlmostEqual(image_origin,expected,places=7)
        full = self._geometry((0,0,200,100))
        corner = winter._flat_gain(full,profile,np.array([0]),np.array([0]))[0,0]
        self.assertAlmostEqual(corner,2.091862,places=6)

    def test_fallback_profile_is_positive_and_monotonic(self):
        inputs = self._geometry((0,0,200,100))
        yy, xx = np.meshgrid(np.linspace(0,1,27),np.linspace(0,1,31),indexing="ij")
        radius = winter._radius2(inputs, yy[:,0]*99, xx[0]*199)
        signal = (.05+.012*yy)*np.exp(-.54*radius)
        model = winter._monotonic_flat(inputs,np.column_stack((xx.ravel(),yy.ravel())),signal.ravel())
        transmission = np.asarray(model["transmission"])
        self.assertEqual(transmission[0],1)
        self.assertGreater(transmission.min(),.3)
        self.assertLess(transmission[-1],.84)
        self.assertTrue(np.all(np.diff(transmission)<=0))
        self.assertLess(np.max(abs(np.diff(transmission,n=2))),1e-3)

    def test_bright_star_protection_holds_color_and_reduces_weak_psf(self):
        yy,xx = np.mgrid[:101,:161]
        blue = np.exp(-((xx-24)**2+(yy-50)**2)/60)
        warm = np.exp(-((xx-72)**2+(yy-50)**2)/60)
        weak = np.exp(-((xx-121)**2+(yy-50)**2)/5)
        base = np.full((101,161,3),.12,np.float32)
        source = base.copy()
        source += blue[...,None]*np.array([.52,.58,.73],np.float32)
        source += warm[...,None]*np.array([.73,.48,.31],np.float32)
        source += weak[...,None]*np.float32(.15)
        source[12,11] = (1,.12,.12)
        protection = winter._star_protection(((24,50,29,1),(72,50,29,1)),161,0,101)
        stars, shrink, _ = winter._stars_for_screen(source,base,base,np.zeros((101,161),np.float32),protection)
        restored = base + stars*(1-base)
        np.testing.assert_allclose(restored[50,[24,72]], source[50,[24,72]], atol=1e-7)
        np.testing.assert_array_equal(shrink[50,[24,72]],0)
        np.testing.assert_array_equal(stars[12,11],0)
        self.assertGreater(shrink[50,122,0],.03)

    def test_blue_halo_magenta_correction_preserves_luminance_and_warm_halo(self):
        yy,xx = np.mgrid[:50,:80]
        blue = np.exp(-((xx-20)**2+(yy-20)**2)/22)
        warm = np.exp(-((xx-58)**2+(yy-20)**2)/22)
        base = np.full((50,80,3),.14,np.float32)
        source = base + blue[...,None]*np.array([.44,.32,.69],np.float32)
        source += warm[...,None]*np.array([.70,.45,.30],np.float32)
        protection = winter._star_protection(((20,20,16,1),(58,20,16,1)),80,0,50)
        stars,_,_ = winter._stars_for_screen(source,base,base,np.zeros((50,80),np.float32),protection)
        reconstructed = base+stars*(1-base)
        blue_halo = reconstructed[20,23]
        self.assertGreater(blue_halo[2],blue_halo[0])
        self.assertLess(blue_halo[0]-blue_halo[1],.025)
        np.testing.assert_allclose(blue_halo @ winter._LUMA,source[20,23] @ winter._LUMA,atol=1e-7)
        np.testing.assert_allclose(reconstructed[20,61],source[20,61],atol=1e-7)

    def test_narrow_reference_matte_does_not_use_entire_search_envelope(self):
        inputs = self._geometry((0,0,200,100))
        coefficient = np.zeros((7,8,3),np.float32)
        coefficient[0,0] = (.04,.04,.04)
        diag = dict(flat={"mode":"adobe-lcp","coefficient":[0,0,0]},
                    coefficient=coefficient,reference_level=[.025]*3,white_balance=[1]*3,
                    natural_scale=.04,sky_scale=.025,natural_coefficient=[np.log(.04)]+[0]*16,
                    reference_match_coefficient=np.zeros((17,3),np.float32))
        sky = np.full((*inputs.shape,3),round(.04*65535),np.uint16)
        reference = sky.copy()
        reference[20:80,100] = [370,245,525]
        reference[50,140] = [370,245,525]
        envelope = np.ones(inputs.shape,np.uint8)
        natural, dbe, alpha = winter._develop_sources(inputs,diag,sky,reference,
            envelope,sky[...,0],0,100)
        self.assertGreater(alpha[50,100],.9)
        self.assertEqual(float(alpha[50,140]),0)
        np.testing.assert_array_equal(alpha[50,101:129],0)
        np.testing.assert_array_equal(natural[50,101],natural[50,129])
        self.assertGreater(natural[50,101,1],.24)
        self.assertLess(dbe[50,100,1],dbe[50,101,1])

    def test_side_terrain_and_sky_openings_are_measured_without_a_hint(self):
        inputs = self._geometry((0,0,200,100))
        yy,xx = np.mgrid[:100,:200]
        terrain = (xx < 55-.32*yy) & ((xx < 18) | (yy < 31) | (yy > 59))
        colors = np.where(terrain,.003,.038)
        reference = winter._encode16(np.repeat(colors[...,None],3,axis=2))
        support, estimate = winter._ground_support(reference,None)
        self.assertEqual(support[19,19],1)
        coefficient = np.zeros((7,8,3),np.float32)
        coefficient[0,0] = (.038,.038,.038)
        diag = dict(flat={"mode":"adobe-lcp","coefficient":[0,0,0]},
                    coefficient=coefficient,reference_level=[.025]*3,white_balance=[1]*3,
                    natural_scale=.038,sky_scale=.025,natural_coefficient=[np.log(.038)]+[0]*16,
                    reference_match_coefficient=np.zeros((17,3),np.float32))
        _,_,alpha = winter._develop_sources(inputs,diag,reference,reference,support,estimate,0,100)
        self.assertGreater(float(np.median(alpha[terrain])),.98)
        self.assertLess(float(alpha[42,27]),.025)

    def test_stack_recovery_fills_broad_sky_deficit_without_expanding_ground(self):
        inputs = self._geometry((0,0,200,100))
        yy,xx = np.mgrid[:100,:200]
        radius = np.hypot(xx-100,yy-51)
        aperture = radius < 39
        sky = np.repeat(np.where(radius<22,.023,.04)[...,None],3,axis=2)
        reference = sky.copy()
        reference[43:80,102,:] = .002
        optical = np.full((100,200),round(.04*65535),np.uint16)
        coefficient = np.zeros((7,8,3),np.float32)
        coefficient[0,0] = .04
        diag = dict(flat={"mode":"adobe-lcp","coefficient":[0,0,0]},
                    coefficient=coefficient,reference_level=[.026]*3,white_balance=[1]*3,
                    natural_scale=.04,sky_scale=.026,natural_coefficient=[np.log(.04)]+[0]*16,
                    reference_match_coefficient=np.zeros((17,3),np.float32),bright_stars=())
        sky = winter._encode16(sky)
        reference = winter._encode16(reference)
        guide = winter._sky_recovery_guide(inputs,diag,sky,aperture)
        a,_,matte = winter._develop_sources(inputs,diag,sky,reference,aperture,optical,0,100,guide)
        self.assertLess(float(matte[51,98]),.03)
        self.assertGreater(float(matte[51,102]),.95)
        self.assertLess(abs(float(a[51,98,1]-a[51,135,1])),.018)
        self.assertLess(float(a[51,102,1]),float(a[51,98,1])*.84)

    def test_recovery_can_follow_local_sky_color_measured_in_reference(self):
        inputs = self._geometry((0,0,200,100))
        yy,xx = np.mgrid[:100,:200]
        radius = np.hypot(xx-110,yy-52)
        clear = np.full((100,200,3),.04,np.float32)
        glow = np.exp(-(radius/16)**2)
        clear += glow[...,None]*np.array([.026,.012,.001],np.float32)
        aperture = radius < 35
        damaged = clear*np.where(aperture,.51,1)[...,None]
        coefficient = np.zeros((7,8,3),np.float32)
        coefficient[0,0] = .04
        diag = dict(flat={"mode":"adobe-lcp","coefficient":[0,0,0]},
                    coefficient=coefficient,bright_stars=())
        fallback = winter._sky_recovery_guide(inputs,diag,winter._encode16(damaged),aperture)
        recovered = winter._sky_recovery_guide(inputs,diag,winter._encode16(damaged),aperture,
                                                winter._encode16(clear))
        self.assertLess(float(fallback[52,110,0]-fallback[52,110,2]),.003)
        self.assertGreater(float(recovered[52,110,0]-recovered[52,110,2]),.020)
        self.assertGreater(float(recovered[52,110,3]),.95)

    def test_starless_psf_measurement_expands_to_remaining_airy_rings(self):
        shape = (240,300)
        yy,xx = np.mgrid[:shape[0],:shape[1]]
        radius = np.hypot(xx-115,yy-104)
        a = .20-.08*np.exp(-radius**2/13**2)+.055*np.exp(-np.square((radius-19)/4))
        b = .19+.14*np.exp(-np.square((radius-26)/6))
        a,b = (winter._encode16(np.repeat(plane[...,None],3,axis=2)) for plane in (a,b))
        stars = winter._starless_footprints(a,b,((115,104,14,1.),))
        self.assertGreater(stars[0][2],32)
        matte = winter._star_protection(stars,shape[1],0,shape[0],exclude=True)
        self.assertGreater(float(matte[104,141]),.90)
        self.assertEqual(float(matte[24,141]),0)

    def test_radial_halo_subtraction_preserves_nonradial_nebula(self):
        shape = (220,240)
        yy,xx = np.mgrid[:shape[0],:shape[1]]
        radius = np.hypot(xx-100,yy-103)
        wing = .31*np.exp(-radius/19)
        image = np.repeat((.17+wing)[...,None],3,axis=2).astype(np.float32)
        nebula = (xx > 121) & (abs(yy-103) < 3)
        image[nebula] += (.065,.020,.027)
        halo = winter._radial_halo_profiles(winter._encode16(image),((100,103,91,1.),))
        clean = winter._subtract_halo_flux(image,halo,shape,shape)
        self.assertLess(float(clean[103,79,0]),.193)
        self.assertGreater(float(clean[103,143,0]-clean[103,57,0]),.06)
        np.testing.assert_array_equal(clean[:8],image[:8])
        self.assertGreaterEqual(float(clean.min()),.163)

    def test_diffuse_signal_zero_on_flat_sky_and_excludes_halos(self):
        rgb = np.full((88,144,3),.2,np.float32)
        guides = np.zeros((*rgb.shape[:2],4),np.float32)
        guides[...,:2] = .2
        guides[...,3] = 1
        guides[30:65,45:110,1] = .29
        rgb[30:65,45:110] += .09
        bright = np.zeros(rgb.shape[:2],np.float32)
        bright[43:53,65:75] = 1
        signal = winter._extract_diffuse(rgb,guides,.004,np.zeros_like(bright),bright)
        np.testing.assert_array_equal(signal[0],0)
        np.testing.assert_array_equal(signal[43:53,65:75],0)
        self.assertGreater(float(signal[48,84,1]),.20)

    def test_proxy_native_rectangle_and_tiff_share_rendering(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            apps = root/"source"
            apps.mkdir()
            inputs = winter.LinearWinterInputs(apps,apps,apps,apps,apps,apps,(0,0,93,153),(153,93),12,{})
            prepared = winter.PreparedLinearWinter(inputs,root/"a.tif",root/"a-empty.tif",{},
                b_source=root/"b.tif",b_starless=root/"b-empty.tif",matte=root/"matte.tif")
            data = np.random.default_rng(3).uniform(0,.4,(153,93,5,3)).astype(np.float32)
            data[...,4,:] *= data[...,3,:]
            with mock.patch.object(winter,"_read_layers",return_value=winter._encode16(data)):
                for lp, nebula, reduction in ((0,0,0),(25,65,45),(100,100,100)):
                    controls = dict(nebula_strength=nebula,star_reduction=reduction)
                    native = winter.render_preview(prepared,lp,bit_depth=16,**controls)
                    path = winter.export_linear_winter(prepared,root/"export.tif",lp,**controls)
                    np.testing.assert_array_equal(native,tifffile.imread(path))
                    roi = winter.render_preview(prepared,lp,roi=(9,21,23,33),bit_depth=16,**controls)
                    np.testing.assert_array_equal(roi,native[21:54,9:32])
                    proxy = winter.render_preview(prepared,lp,max_width=39,bit_depth=16,**controls)
                    area = cv2.resize(native,(39,64),interpolation=cv2.INTER_AREA)
                    np.testing.assert_allclose(proxy,area,atol=1)


if __name__ == "__main__":
    unittest.main()
