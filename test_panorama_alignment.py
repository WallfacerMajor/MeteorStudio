import tempfile
import unittest
import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
import tifffile

from panorama_alignment import (
    _read_proxy_bgr,
    _source_projection_candidates,
    solve_from_sidereal_reference_stars,
    _star_rich_crop_centers,
    fit_mercator_from_anchors,
    make_panorama_proxy,
    panorama_size,
    project_sky_mercator,
    radec_to_source_pixels,
    read_tiff_region,
    source_pixels_to_radec,
    target_pixels_to_radec,
)


class PanoramaAlignmentTests(unittest.TestCase):
    def test_sidereal_reference_is_only_seed_for_current_stars(self):
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.json"
            reference_path.write_text(json.dumps({
                "source_raw": "reference.NEF", "raw_size": [8280, 5520],
                "source_astap": {"method": "astap", "camera_fit": {
                    "proxy_size": [1400, 933], "star_matches": 77,
                    "params": [0.0, 0.0, 0.0, 1.0]}}}), encoding="utf-8")
            first = datetime(2026, 12, 13, 20, 0)
            quarter_turn = timedelta(seconds=86164.0905 / 4)
            captured_seed = {}
            def fit_current_stars(_proxy, _size, seed, _catalogue, *, strict_seed):
                captured_seed.update(json.loads(json.dumps(seed)))
                self.assertTrue(strict_seed)
                return {"star_matches": 80, "holdout_count": 20}
            with patch("panorama_alignment._read_proxy_bgr",
                       return_value=np.zeros((933, 1400, 3), np.uint8)), \
                 patch("panorama_alignment._raw_capture_metadata",
                       side_effect=[(first + quarter_turn, "NIKON", "Z8"),
                                    (first, "NIKON", "Z8")]), \
                 patch("panorama_alignment.fit_source_camera",
                       side_effect=fit_current_stars):
                result = solve_from_sidereal_reference_stars(
                    Path("current.png"), (8280, 5520), "current.NEF", reference_path)
            self.assertEqual(result["method"], "sidereal_verified_camera")
            self.assertEqual(result["camera_fit"]["holdout_count"], 20)
            self.assertAlmostEqual(captured_seed["camera_fit"]["params"][2],
                                   -np.pi / 2, places=5)

    def test_sidereal_solution_never_uses_unrotated_tan_fallback(self):
        sidereal = {"method": "sidereal_verified_camera", "camera_fit": {"params": [1]}}
        choices = _source_projection_candidates(sidereal)
        self.assertEqual([name for name, _model, _margin in choices],
                         ["full_camera", "full_camera"])
        self.assertTrue(all(model is sidereal for _name, model, _margin in choices))
        self.assertEqual(len(_source_projection_candidates({"method": "astap",
                                                          "camera_fit": {"params": [1]}})), 4)

    def test_plate_solve_crop_follows_measured_star_field(self):
        rng = np.random.default_rng(23)
        image = np.zeros((400, 600, 3), np.uint8)
        image[:200] = 25 + rng.integers(0, 7, (200, 600, 3), dtype=np.uint8)
        image[200:] = rng.integers(20, 160, (200, 600, 3), dtype=np.uint8)
        for x, y in rng.integers([20, 20], [580, 185], (220, 2)):
            cv2.circle(image, (int(x), int(y)), 2, (230, 230, 230), -1)
        centers = _star_rich_crop_centers(image)
        self.assertTrue(centers)
        self.assertLess(centers[0][1], .4)
        self.assertAlmostEqual(centers[0][0], .5, delta=.11)
        flipped = _star_rich_crop_centers(image[::-1].copy())
        self.assertGreater(flipped[0][1], .6)

    def test_unicode_proxy_path_reads_exact_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "星点对齐" / "原片代理.png"
            path.parent.mkdir()
            expected = np.zeros((11, 17, 3), np.uint8)
            expected[2:7, 4:12] = (11, 101, 210)
            path.write_bytes(cv2.imencode(".png", expected)[1].tobytes())
            np.testing.assert_array_equal(_read_proxy_bgr(path), expected)

    def test_compressed_tiff_region_is_exact_and_input_is_unchanged(self):
        image = np.random.default_rng(3).integers(0, 65535, (119, 127, 4), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.tif"
            tifffile.imwrite(path, image, photometric="rgb", compression="zlib", rowsperstrip=13)
            before = path.stat().st_mtime_ns, path.stat().st_size
            self.assertEqual(panorama_size(path), (127, 119))
            for box in ((5, 7, 40, 31), (0, 110, 127, 119)):
                x0, y0, x1, y1 = box
                np.testing.assert_array_equal(read_tiff_region(path, box), image[y0:y1, x0:x1])
            self.assertEqual((path.stat().st_mtime_ns, path.stat().st_size), before)

    def test_panorama_proxy_writes_unicode_output_path(self):
        image = np.full((31, 47, 3), 32768, dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.tif"
            target = Path(directory) / "真星代理" / "河前.jpg"
            tifffile.imwrite(source, image, photometric="rgb", compression="zlib",
                             rowsperstrip=7)
            self.assertEqual(make_panorama_proxy(source, target, width=24), (24, 16))
            self.assertEqual(_read_proxy_bgr(target).shape, (16, 24, 3))

    def test_mercator_fit_recovers_orientation_and_roundtrips(self):
        radec = np.array([[24, 37], [57, 12], [92, -7], [111, 31], [179, 4], [231, -12]], float)
        params = np.array([.3, -.2, .45, 700.], float)
        points = project_sky_mercator(radec, params, 1400)
        fit = fit_mercator_from_anchors(radec, points, 1400, 1200)
        self.assertLess(fit["median_residual_px"], 1e-4)
        np.testing.assert_allclose(project_sky_mercator(radec, np.array(fit["params"]), 1400), points, atol=1e-3)
        np.testing.assert_allclose(target_pixels_to_radec(points, params, 1400), radec, atol=1e-6)
        cropped = (.0106809, .7231865)
        crop_points = project_sky_mercator(radec, params, 1400, cropped)
        crop_fit = fit_mercator_from_anchors(radec, crop_points, 1400, 1200, cropped)
        self.assertLess(crop_fit["median_residual_px"], 1e-4)
        np.testing.assert_allclose(target_pixels_to_radec(crop_points, params, 1400, cropped),
                                   radec, atol=1e-6)

    def test_astap_tan_roundtrip_preserves_exact_raw_pixel_coordinates(self):
        astap = {"size": [1400, 934], "crop": [140, 117, 1120, 700, 2],
                 "wcs": {"CRPIX1": 1120.5, "CRPIX2": 700.5,
                         "CRVAL1": 143.65, "CRVAL2": .45,
                         "CD1_1": -.03963, "CD1_2": -.03210,
                         "CD2_1": -.03217, "CD2_2": .03956}}
        points = np.array([[300, 400], [5200, 1900], [6144.5, 2017.7]], float)
        radec = source_pixels_to_radec(points, (7028, 4688), astap)
        recovered, front = radec_to_source_pixels(radec, (7028, 4688), astap)
        self.assertTrue(front.all())
        np.testing.assert_allclose(recovered, points, atol=1e-6)
        astap["crop"] = [420, 0, 560, 373, 2]
        off_center_world = source_pixels_to_radec(points, (7028, 4688), astap)
        off_center_pixels, front = radec_to_source_pixels(off_center_world, (7028, 4688), astap)
        self.assertTrue(front.all())
        np.testing.assert_allclose(off_center_pixels, points, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
