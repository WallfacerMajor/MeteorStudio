"""Pixel and TIFF-container checks for strip copy and overview reuse."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import zlib

import imagecodecs
import numpy as np
import tifffile
from PIL import ImageCms

import panorama_composite as panorama
from panorama_overview_cache import PanoramaOverview


class M40PanoramaTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="meteor-m40-panorama-")))
        self.enterContext(patch.dict(os.environ, {
            "METEOR_CACHE_DIR": str(self.root / "cache"), "METEOR_CACHE_DISABLE": "0",
            "METEOR_CACHE_MIN_FREE_GB": "0", "METEOR_CACHE_CONFIG": str(self.root / "config.json"),
        }))
        inputs = self.root / "input"
        inputs.mkdir()
        self.base_path = inputs / "base.tif"
        self.base = np.random.default_rng(501).integers(400, 30000, (181, 177, 4), np.uint16)
        self.base[:, :, 3] = 65535
        self.base[60:75, 39:54, 3] = 0
        self.base[84:102, 17:104, :3] = 1800
        self.base[84:102, 17:104, 3] = 23000
        self.profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.tags = {"iccprofile": self.profile, "resolution": (300, 240), "resolutionunit": "CENTIMETER",
                     "metadata": None, "photometric": "rgb", "extrasamples": "assocalpha",
                     "extratags": [(274, "H", 1, 4, False)]}
        aligned = np.full((70, 98, 3), 9000, np.uint16)
        aligned[31:34, 15:87] = 47000
        aligned[31:34, 28:34] = 55000
        aligned_path = inputs / "aligned.tif"
        tifffile.imwrite(aligned_path, aligned, photometric="rgb")
        track = {"id": "track-a", "enabled": True, "status": "verified", "source_raw": str(aligned_path),
                 "aligned_rgb16": str(aligned_path), "aligned_offset_xy": [21, 36],
                 "target_endpoints_xy": [[35, 68], [110, 68]], "mask_width_px": 10, "feather_px": 4,
                 "target_erasures": [[[75, 56], [91, 56], [91, 77], [75, 77]]], "exposure_ev": .1}
        self.project = {"base_path": str(self.base_path), "base_shape": list(self.base.shape),
                        "tracks": [track, {**track, "id": "track-b", "exposure_ev": .2,
                                           "target_endpoints_xy": [[35, 69], [109, 69]]}],
                        "global_exposure_ev": .25}

    def reference(self):
        result = self.base.copy()
        layer = np.zeros(self.base.shape[:2] + (3,), np.uint16)
        for track in self.project["tracks"]:
            (x0, y0, x1, y1), signal, _ = panorama._prepare_track(track, list(self.base.shape), .25)
            signal[self.base[y0:y1, x0:x1, 3] == 0] = 0
            panorama._blend_roi(result[y0:y1, x0:x1, :3], signal, track.get("blend_mode", "screen"))
            panorama._blend_roi(layer[y0:y1, x0:x1], signal, track.get("blend_mode", "screen"))
        return result, layer

    def check_result(self, report):
        expected, layer = self.reference()
        with tifffile.TiffFile(report["output_tiff"]) as result:
            page = result.pages[0]
            self.assertFalse(result.is_bigtiff)
            self.assertEqual(page.extrasamples, (1,))
            self.assertEqual(page.resolution, (300, 240))
            self.assertEqual(page.resolutionunit, 3)
            self.assertEqual(page.tags[274].value, 4)
            self.assertEqual(bytes(page.tags[34675].value), self.profile)
            self.assertTrue(np.array_equal(page.asarray(), expected))
        self.assertTrue(np.array_equal(tifffile.imread(report["meteor_layer_tiff"]), layer))

    def test_warm_export_skips_unaffected_data_and_preserves_bigtiff_tags(self):
        rows = 16
        # PTGui may pad a partial final strip with full-row data.
        encoded = []
        for row in range(0, len(self.base), rows):
            block = np.full((rows, self.base.shape[1], 4), 12345, np.uint16)
            original = self.base[row:row + rows]
            block[:len(original)] = original
            encoded.append(zlib.compress(imagecodecs.delta_encode(block, axis=-2).tobytes(), 1))
        with tifffile.TiffWriter(self.base_path, bigtiff=True, byteorder="<") as writer:
            writer.write(iter(encoded), shape=self.base.shape, dtype=np.uint16,
                         rowsperstrip=rows, predictor=2, compression=8, **self.tags)
        with patch.object(panorama, "_decode_strip", wraps=panorama._decode_strip) as decode:
            cold = panorama.export_data(self.project, self.root / "cold", True)
            cold_indices = [call.args[2] for call in decode.call_args_list]
            self.assertEqual(cold_indices, list(range(len(encoded))))
            decode.reset_mock()
            warm = panorama.export_data(self.project, self.root / "warm", True)
            warm_indices = [call.args[2] for call in decode.call_args_list]
            self.assertGreater(len(warm_indices), 1)
            self.assertLess(len(warm_indices), len(cold_indices) // 2)
            self.assertEqual(warm_indices[-1], len(encoded) - 1)
            self.assertNotIn(0, warm_indices)
            self.assertNotIn(10, warm_indices)
        self.check_result(warm)
        for key in ("preview_jpg", "labeled_jpg"):
            self.assertEqual(Path(cold[key]).read_bytes(), Path(warm[key]).read_bytes())
        with tifffile.TiffFile(warm["output_tiff"]) as warm_tiff:
            for index in set(range(len(encoded))) - set(warm_indices):
                self.assertEqual(panorama._encoded_strip(warm_tiff, warm_tiff.pages[0], index), encoded[index])

    def test_big_endian_and_tiles_fall_back_with_identical_pixels(self):
        for layout in ({"rowsperstrip": 23, "byteorder": ">"}, {"tile": (32, 32), "byteorder": "<"}):
            with self.subTest(layout=layout):
                self.base_path = self.base_path.with_name(f"base-{len(layout)}-{layout['byteorder'] == '<'}.tif")
                self.project["base_path"] = str(self.base_path)
                tifffile.imwrite(self.base_path, self.base, compression="deflate", predictor=2,
                                 **layout, **self.tags)
                self.check_result(panorama.export_data(self.project, self.root / "out", True))

    def test_overview_full_identity_invalidates_restored_mtime_change(self):
        tifffile.imwrite(self.base_path, self.base, rowsperstrip=16, **self.tags)
        info = panorama._tiff_info(self.base_path)
        layout = {"shape": self.base.shape[:2], "scale": 1.0, "rows": 16}
        cold = PanoramaOverview(self.base_path, info, **layout)
        self.assertFalse(cold.hit)
        cold.put_band(0, self.base, self.base)
        cold.finish(self.base_path)
        self.assertTrue(PanoramaOverview(self.base_path, info, **layout).hit)
        with tifffile.TiffFile(self.base_path) as tif:
            offset = tif.pages[0].dataoffsets[6] + 317
        stamp = self.base_path.stat()
        with self.base_path.open("r+b") as stream:
            stream.seek(offset)
            original = stream.read(1)
            stream.seek(offset)
            stream.write(bytes((original[0] ^ 0x80,)))
        os.utime(self.base_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(self.base_path.stat().st_size, stamp.st_size)
        self.assertFalse(PanoramaOverview(self.base_path, info, **layout).hit)

    def test_editable_psb_masks_match_exact_16bit_weight(self):
        from psd_tools import PSDImage

        from panorama_ps_layers import export_ps_layers_data

        tifffile.imwrite(self.base_path, self.base, rowsperstrip=17, compression="deflate", **self.tags)
        result = export_ps_layers_data(self.project, self.root / "psb")
        document = PSDImage.open(result["psb_path"])
        self.assertEqual((document.version, document.depth), (2, 16))
        for index, item in enumerate(result["layers"]):
            track = self.project["tracks"][index]
            (x0, y0, x1, y1), weighted, weight = panorama._prepare_track(track, list(self.base.shape), .25)
            valid = self.base[y0:y1, x0:x1, 3] != 0
            effective = np.maximum(weight, weighted.max(axis=2) / 65535).clip(0, 1) * valid
            effective = np.where(effective > 0, np.maximum(1, np.rint(effective * 65535)), 0).astype(np.uint16)
            left, top, right, bottom = item["box"]
            reference = effective[top-y0:bottom-y0, left-x0:right-x0]
            stored = document[index]._channels[-1].get_data(right-left, bottom-top, 16)
            self.assertTrue(np.array_equal(np.frombuffer(stored, dtype=">u2").reshape(reference.shape), reference))
            self.assertTrue(np.array_equal(tifffile.imread(item["mask_tiff"]), reference))
