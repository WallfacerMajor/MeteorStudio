from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import tifffile

from meteor_cli_star import reduce_local, star_preview
from star_reduction import STAR_REDUCE_HALO, reduce_stars_array, reduce_stars_file, separate_stars_atomic
from white_balance import read_source


def _disk(color, size=37, center=None):
    if center is None:
        center = ((size - 1) / 2,) * 2
    yy, xx = np.ogrid[:size, :size]
    radius = np.hypot(yy - center[0], xx - center[1])
    background = np.full((size, size, 3), .06, np.float32)
    clipped = radius <= 6.45
    shoulder = .9 * np.exp(-1.2 * np.maximum(0, radius - 6.45))
    original = background + shoulder[..., None].astype(np.float32) * np.asarray(color, np.float32)
    original[clipped] = 1
    return original, background, clipped


def _u16(pixels):
    return np.rint(np.clip(pixels, 0, 1) * 65535).astype(np.uint16)


class StarReductionAtomicTests(unittest.TestCase):
    def test_saturated_disc_contracts_without_flattening_or_angular_rims(self):
        original, background, clipped = _disk((.95, .95, .95))
        reduced = reduce_stars_array(original, background, 1)
        white = reduced[..., 0] >= .94
        self.assertLess(int(white.sum()), .65 * clipped.sum())
        self.assertGreater(int(white.sum()), .15 * clipped.sum())
        self.assertGreater(float(reduced[18, 18, 0]), .99)
        self.assertLess(float(reduced[18, 18, 0]), 1)
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)[None, :]
        radius = np.arange(0, 9, .05)[:, None]
        samples = cv2.remap(reduced[..., 0],
                            (18 + radius * np.cos(angles)).astype(np.float32),
                            (18 + radius * np.sin(angles)).astype(np.float32),
                            cv2.INTER_LINEAR)
        for level in (.65, .85, .94):
            contour = (samples >= level).sum(axis=0) * .05
            self.assertLessEqual(np.ptp(contour), .4)

    def test_rim_recovers_measured_warm_and_cool_colors_and_keeps_neutral(self):
        for color in ((1, .59, .22), (.22, .59, 1), (.95, .95, .95)):
            with self.subTest(color=color):
                original, background, clipped = _disk(color)
                reduced = reduce_stars_array(original, background, 1)
                plain = reduce_stars_array(original, background, 1, recover_color=False)
                rim = clipped & (plain[..., 0] > .3) & (plain[..., 0] < .85)
                self.assertGreater(rim.sum(), 10)
                np.testing.assert_allclose(plain[rim, 0], plain[rim, 2], atol=1e-6)
                red_blue = np.mean(reduced[rim, 0] - reduced[rim, 2])
                if color[0] == color[2]:
                    np.testing.assert_allclose(reduced, plain, atol=1e-6)
                else:
                    self.assertGreater(red_blue * np.sign(color[0] - color[2]), .1)

    def test_broad_stellar_shoulder_contracts_at_mid_strength(self):
        dy, dx = np.ogrid[-40:41, -40:41]
        radius2 = dx * dx + dy * dy
        background = np.full((81, 81, 3), .12, np.float32)
        signal = np.exp(-radius2 / (2 * 4.2**2)) + .27 * np.exp(-radius2 / (2 * 8.2**2))
        original = np.minimum(1, background + signal[..., None] * np.array([1, .85, .65], np.float32))
        threshold = .5 * original.max()
        original_area = np.count_nonzero(original.max(axis=2) >= threshold)
        for method in ("natural", "local"):
            with self.subTest(method=method):
                result = reduce_stars_array(original, background, .55, method=method)
                reduced_area = np.count_nonzero(result.max(axis=2) >= threshold)
                self.assertLessEqual(reduced_area / original_area, .72)
                self.assertGreaterEqual(result.max(), .95 * original.max())

    def test_one_and_two_pixel_apex_keep_95_percent_of_stellar_signal(self):
        base = np.full((23, 31, 3), 7000, np.uint16)
        for size in (1, 2):
            region = np.s_[9:9 + size, 11:11 + size]
            original = base.copy()
            original[region] = [28000, 24000, 20000]
            reduced = reduce_stars_array(original, base, 1)
            self.assertTrue(np.all(reduced[region] < original[region]))
            self.assertTrue(np.all(reduced[region] - base[region] >= .95 * (original[region] - base[region])))
            reduced[region] = base[region]
            np.testing.assert_array_equal(reduced, base)

    def test_compact_flat_tops_with_bright_shoulders_keep_their_peak(self):
        y, x = np.ogrid[:43, :43]
        base = np.full((43, 43, 3), .13, np.float32)
        for center, sigma in (((19, 21), 1.6), ((19.5, 21.5), 1.6), ((19.3, 21.6), 2.1)):
            radius2 = (y - center[0]) ** 2 + (x - center[1]) ** 2
            halo = np.exp(-radius2 / (2 * sigma ** 2))
            stellar = np.minimum(1 - base, halo[..., None] * np.array([1.04, 1.01, .95], np.float32))
            source = base + stellar
            peak_image = stellar.max(axis=2)
            shoulder = (peak_image > .15 * stellar.max()) & (peak_image < .75 * stellar.max())
            for amount in (.55, 1):
                reduced = reduce_stars_array(source, base, amount)
                self.assertGreaterEqual((reduced - base).max(), .95 * stellar.max())
                self.assertLess((reduced - base).max(axis=2)[shoulder].sum(),
                                .92 * peak_image[shoulder].sum())

    def test_nearby_disconnected_star_cannot_tint_a_neutral_disc(self):
        neutral, base, clipped = _disk((.95, .95, .95), 59, (29, 22))
        warm, _, _ = _disk((1, .59, .22), 59, (29, 40))
        y, x = np.ogrid[:59, :59]
        neutral = np.where((np.hypot(y - 29, x - 22) <= 8)[..., None], neutral, base)
        warm = np.where((np.hypot(y - 29, x - 40) <= 8)[..., None], warm, base)
        reduced = reduce_stars_array(np.maximum(neutral, warm), base, 1)
        np.testing.assert_allclose(reduced[clipped, 0], reduced[clipped, 2], atol=1e-6)

    def test_downsampled_preview_weakens_contraction_continuously(self):
        source, base, _ = _disk((.95, .95, .95))
        changes = [np.mean(source - reduce_stars_array(source, base, .65, step=step))
                   for step in (1, 1.01, 2, 4, 8)]
        self.assertTrue(np.all(np.diff(changes) < 0))
        self.assertLess(changes[0] - changes[1], .001)

    def test_mask_holds_foreground_and_strong_endpoint(self):
        original, background, _ = _disk((1, .59, .22))
        source = _u16(original)
        base = _u16(background)
        mask = np.ones(source.shape[:2], np.float32)
        mask[18:] = 0
        reduced = reduce_stars_array(source, base, .8, mask=mask)
        np.testing.assert_array_equal(reduced[18:], source[18:])
        self.assertLess(int(reduced[15, 18, 0]), int(source[15, 18, 0]))
        strong = reduce_stars_array(source, base, 1, method="strong", mask=mask)
        np.testing.assert_array_equal(strong[:18], base[:18])
        np.testing.assert_array_equal(strong[18:], source[18:])

    def test_halo_tiles_match_full_image_and_file_strip_export(self):
        size = 294
        base = np.full((size, size, 3), 3932, np.uint16)
        source = base.copy()
        # Place warm and cool clipped disks across both tile boundaries and
        # at the actual image corner, where OpenCV's border mode is used.
        for offset, color in (((3, 7), (.95, .95, .95)),
                              ((125.3, 127.8), (1, .59, .22)),
                              ((255.8, 255.2), (.22, .59, 1))):
            disk, _, _ = _disk(color, size, offset)
            source = np.maximum(source, _u16(disk))
        mask = np.repeat(np.linspace(0, 1, size, dtype=np.float32)[:, None], size, axis=1)
        full = reduce_stars_array(source, base, .87, mask=mask)
        halo = STAR_REDUCE_HALO
        self.assertLessEqual(halo, 8)
        for block in (128, 256):
            tiled = np.empty_like(source)
            for y0 in range(0, size, block):
                y1 = min(size, y0 + block)
                py0, py1 = max(0, y0 - halo), min(size, y1 + halo)
                for x0 in range(0, size, block):
                    x1 = min(size, x0 + block)
                    px0, px1 = max(0, x0 - halo), min(size, x1 + halo)
                    region = np.s_[py0:py1, px0:px1]
                    rendered = reduce_stars_array(source[region], base[region], .87, mask=mask[region])
                    tiled[y0:y1, x0:x1] = rendered[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
            self.assertLessEqual(np.abs(tiled.astype(np.int32) - full).max(), 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, starless = root / "source.tif", root / "base.tif"
            tifffile.imwrite(original, source, photometric="rgb")
            tifffile.imwrite(starless, base, photometric="rgb")
            output = reduce_stars_file(original, starless, root / "export" / "result.tif", amount=.87)
            actual = tifffile.imread(output)
            expected = reduce_stars_array(source, base, .87)
            self.assertLessEqual(np.abs(actual.astype(np.int32) - expected).max(), 1)

    def test_cli_preview_matches_the_16_bit_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, base, _ = _disk((1, .59, .22))
            original, starless = root / "source.tif", root / "base.tif"
            tifffile.imwrite(original, _u16(source), photometric="rgb")
            tifffile.imwrite(starless, _u16(base), photometric="rgb")
            frames, _, size = star_preview(original, starless, "local")
            precise, _, _ = star_preview(original, starless, "local", .7)
            result = reduce_local({"original_path": str(original), "starless_path": str(starless),
                                   "output_dir": str(root / "export"), "amount": .7})
            self.assertEqual(size, (37, 37))
            np.testing.assert_array_equal(frames[7], precise[0])
            exact = tifffile.imread(result["image_path"])
            np.testing.assert_array_equal(precise[0], np.rint(exact.astype(np.float32) / 257).astype(np.uint8))

    def test_automatic_separation_uses_math_when_starnet_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y, x = np.ogrid[:48, :48]
            image = np.full((48, 48, 3), .1, np.float32)
            image += (.35 * np.exp(-((x - 20) ** 2 + (y - 19) ** 2) / 4))[..., None]
            source = root / "photo.tif"
            tifffile.imwrite(source, _u16(image), photometric="rgb")
            missing = root / "missing" / "starnet2"
            output = separate_stars_atomic(source, root / "export", starnet=missing)
            with self.assertRaises(FileNotFoundError):
                separate_stars_atomic(source, root / "export", method="starnet", starnet=missing)
            reduced = tifffile.imread(output)
            self.assertEqual(reduced.dtype, np.uint16)
            self.assertEqual(reduced.shape, image.shape)
            self.assertLess(int(reduced[19, 20, 0]), int(_u16(image)[19, 20, 0]))
            np.testing.assert_array_equal(tifffile.imread(source), _u16(image))

    def test_explicit_starnet_mode_requires_consent_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "photo.tif"
            tifffile.imwrite(source, np.full((32, 40, 3), 6000, np.uint16), photometric="rgb")
            # An executable path and readable license are present. An isolated
            # installation never has a consent record for this fixture license.
            program = root / "starnet2"
            program.write_bytes(b"test fixture, never executed")
            license_text = root / "LICENSE.txt"
            license_text.write_text(f"Unapproved fixture license: {root.name}", encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "明确同意"):
                separate_stars_atomic(source, root / "export", method="starnet", starnet=program)
            self.assertFalse(list((root / "export").rglob("*.tif")))

    def test_preview_and_export_use_the_same_tiff_orientation_as_the_darkroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, starless = root / "source.tif", root / "base.tif"
            stored = np.arange(12 * 16 * 3, dtype=np.uint16).reshape(12, 16, 3) * 90
            for orientation in range(1, 9):
                with self.subTest(orientation=orientation):
                    tifffile.imwrite(original, stored, photometric="rgb",
                                     extratags=[(274, "H", 1, orientation, False)])
                    display = read_source(original)
                    preview_bgr = cv2.imdecode(np.fromfile(original, np.uint8), cv2.IMREAD_UNCHANGED)
                    np.testing.assert_array_equal(preview_bgr[..., ::-1], display)
                    tifffile.imwrite(starless, display, photometric="rgb")
                    frames, full, size = star_preview(original, starless, "local", 0)
                    self.assertEqual(size, display.shape[:2][::-1])
                    display_u8 = np.rint(display.astype(np.float32) / 257).astype(np.uint8)
                    np.testing.assert_array_equal(full, display_u8)
                    np.testing.assert_array_equal(frames[0], display_u8)
                    output = reduce_stars_file(original, starless, root / "export" / f"{orientation}.tif", amount=0)
                    np.testing.assert_array_equal(tifffile.imread(output), display)


if __name__ == "__main__":
    unittest.main()
