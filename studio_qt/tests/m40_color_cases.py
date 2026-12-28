"""M4.0 darkroom precision, strip output, and prepared sky reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtGui import QColorSpace

from background_tasks import CancellationToken, TaskCancelledError
from light_pollution import correct, encode_linear_u16, estimate, estimate_prepared, field, protection
from studio_qt.modules.darkroom_color import color_info, transform_srgb, write_color_tiff
from studio_qt.modules.darkroom_module import _pollution_inputs
from studio_qt.modules.darkroom_color import signature
from white_balance import decode_srgb


def reference_codes(values):
    values = np.asarray(values, dtype=np.float64)
    return np.rint(np.where(values <= .0031308, values * 12.92,
                            1.055 * np.maximum(values, 0.) ** (1 / 2.4) - .055) * 65535
                   ).clip(0, 65535).astype(np.uint16)


def reference_protection(x, y, rectangles):
    weight = np.ones((y.size, x.size), np.float32)
    for x0, y0, x1, y1 in rectangles:
        dx = np.maximum(np.maximum(x0 - x, x - x1), 0)
        dy = np.maximum(np.maximum(y0 - y, y - y1), 0)
        fade = np.clip(np.sqrt(dx * dx + dy * dy) / .025, 0, 1)
        weight *= fade * fade * (3 - 2 * fade)
    return weight


class PollutionPrecisionCases(unittest.TestCase):
    def test_exhaustive_and_dense_float_lut(self):
        codepoints = np.arange(65536, dtype=np.float64) / 65535
        inputs = np.concatenate((codepoints, decode_srgb(codepoints), np.linspace(0, .02, 500_000),
                                 np.linspace(.00313079, .00313081, 120_001),
                                 np.linspace(0, 1, 1_000_001)))
        error = np.abs(encode_linear_u16(inputs).astype(np.int32) - reference_codes(inputs))
        self.assertLessEqual(error.max(), 1)

    def test_shared_channel_limiter_and_protection_at_strip_offsets(self):
        rng = np.random.default_rng(39)
        image = rng.integers(0, 65536, (239, 713, 3), dtype=np.uint16)
        image[:79] >>= 6
        image[79:170] >>= 3
        model = {"amplitude": [.04, .09, .005]}
        origin = (13, 102)
        h, w = 400, 735
        x = (origin[0] + np.arange(image.shape[1])[None, :]) / (w - 1)
        y = (origin[1] + np.arange(image.shape[0])[:, None]) / (h - 1)
        rectangles = [[.42, .16, .85, .29], [.58, .2, .67, .91], [0., 0., .13, .21]]
        np.testing.assert_array_equal(protection(x, y, rectangles), reference_protection(x, y, rectangles))
        for boxes in ([], rectangles):
            for direction in ("top", "bottom", "left", "right"):
                settings = {"direction": direction, "start": .18, "falloff": 1.42, "strength": .68,
                            "protected": boxes}
                amount = field(x, y, settings) * reference_protection(x, y, boxes) * settings["strength"]
                background = amount[..., None] * np.asarray(model["amplitude"])
                linear = decode_srgb(image.astype(np.float64) / 65535)
                limiter = np.minimum(1., np.min(linear * .98 / np.maximum(background, 1e-12), axis=2))
                expected = reference_codes(np.maximum(0., linear - background * limiter[..., None]))
                expected[amount == 0] = image[amount == 0]
                result = correct(image, settings, model, (h, w), origin)
                self.assertLessEqual(np.abs(result.astype(np.int32) - expected).max(), 1)
                np.testing.assert_array_equal(result[amount == 0], image[amount == 0])


class DarkroomStripCases(unittest.TestCase):
    def test_ordered_deflate_associated_alpha_icc_and_cancel(self):
        rng = np.random.default_rng(16)
        straight = rng.integers(0, 65536, size=(161, 233, 3), dtype=np.uint16)
        alpha = rng.integers(0, 65536, size=(161, 233, 1), dtype=np.uint16)
        alpha[2:8] = 0
        premultiplied = np.rint(straight.astype(np.float64) * alpha / 65535).astype(np.uint16)
        rgba = np.concatenate((premultiplied, alpha), axis=2)
        space = QColorSpace(QColorSpace.NamedColorSpace.DisplayP3)
        with TemporaryDirectory() as folder:
            source, target, cancelled = [Path(folder) / filename for filename in ("source.tif", "result.tif", "stop.tif")]
            tifffile.imwrite(source, rgba, photometric="rgb", extrasamples=["assocalpha"],
                             rowsperstrip=37, iccprofile=bytes(space.iccProfile()), resolution=(240, 300),
                             resolutionunit=2)
            info = color_info(source)
            unassociated = np.zeros(straight.shape, dtype=np.float32)
            np.divide(premultiplied.astype(np.float32) * 65535, alpha, out=unassociated, where=alpha > 0)
            unassociated = np.rint(unassociated).clip(0, 65535).astype(np.uint16)
            expected = transform_srgb(unassociated, info.profile)
            expected = np.rint(expected.astype(np.float32) * (alpha / 65535)).astype(np.uint16)
            update = lambda rgb, *_: transform_srgb(rgb, info.profile)
            write_color_tiff(source, target, update, CancellationToken("m40", 1), lambda *_: None, info=info)
            with tifffile.TiffFile(target) as out:
                page = out.pages[0]
                np.testing.assert_array_equal(page.asarray()[..., :3], expected)
                np.testing.assert_array_equal(page.asarray()[..., 3:], alpha)
                self.assertEqual(page.resolution, (240., 300.))
                self.assertEqual(tuple(page.extrasamples), (1,))
                self.assertEqual(QColorSpace.fromIccProfile(page.tags[34675].value),
                                 QColorSpace(QColorSpace.NamedColorSpace.SRgb))
            stop = Event()
            with self.assertRaises(TaskCancelledError):
                write_color_tiff(source, cancelled, update, CancellationToken("m40", 2, stop),
                                 lambda *_: stop.set(), info=info)
            self.assertFalse(cancelled.exists())
            self.assertFalse(cancelled.with_suffix(".partial.tif").exists())

    def test_prepared_estimate_only_reads_sky_once_across_changes(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "sky.tif"
            bright = np.broadcast_to(np.linspace(2400, 16000, 180, dtype=np.uint16)[:, None, None], (180, 260, 3))
            tifffile.imwrite(source, bright, photometric="rgb", rowsperstrip=20)
            stamp = signature(source)
            settings = {"direction": "bottom", "start": .18, "falloff": 1.42, "strength": .68,
                        "protected": []}
            token = CancellationToken("m40", 1)
            with patch("pretrained_detection.sky_mask", return_value=None) as sky:
                first = _pollution_inputs(stamp).get(token)
                model = estimate_prepared(first, settings, token)
                again = _pollution_inputs(stamp).get(token)
                model_changed = estimate_prepared(again, {**settings, "falloff": 2.0}, token)
                self.assertIs(again, first)
                self.assertEqual(sky.call_count, 1)
                self.assertNotEqual(model, model_changed)
                self.assertEqual(estimate(bright, settings, token), model)


if __name__ == "__main__":
    unittest.main()
