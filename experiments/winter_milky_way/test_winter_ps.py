import tempfile
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

try:
    from psd_tools import PSDImage
except ImportError:
    PSDImage = None

from experiments.winter_milky_way.psd_write import Layer, write_document
from experiments.winter_milky_way.winter_ps import _component_layers, _signal_settings
from experiments.winter_milky_way.winter_ps import export_photoshop
from experiments.winter_milky_way.engine import analyze
from experiments.winter_milky_way.winter_workflow import PreparedImage
from experiments.winter_milky_way.region_masks import new_mask, set_raster


class PhotoshopTests(unittest.TestCase):
    def test_r8_reference_signal_only_for_fully_disabled_layer(self):
        low = {"strength": 62, "galaxy": 35, "emission": 12, "masks": []}
        self.assertEqual(_signal_settings(low, "galaxy")["galaxy"], 35)
        self.assertEqual(_signal_settings(low, "emission")["emission"], 12)
        local = {"strength": 62, "emission": 0, "masks": [
            {"enabled": True, "layer": "emission", "values": {"strength": 80}}]}
        self.assertEqual(_signal_settings(local, "emission")["emission"], 0)
        local["masks"][0]["enabled"] = False
        self.assertEqual(_signal_settings(local, "emission")["emission"], 45)
        off = {"strength": 0, "galaxy": 0, "masks": []}
        self.assertEqual(_signal_settings(off, "galaxy")["strength"], 75)
        self.assertEqual(_signal_settings(off, "galaxy")["galaxy"], 70)

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_layer_mask_alpha_and_signed_recomposition(self):
        with tempfile.TemporaryDirectory() as directory:
            base = np.full((24, 30, 3), 20000, np.uint16)
            plus = np.zeros_like(base)
            plus[3:20, 5:25] = 9000
            minus = np.zeros_like(base)
            minus[8:14, 10:22] = 4000
            result = base.astype(np.int32) + plus - minus
            result = result.astype(np.uint16)
            mask = np.where(np.any(plus != 0, axis=2), 65535, 0).astype(np.uint16)
            path = Path(directory) / "test.psd"
            write_document(path, [Layer("原图", base), Layer("正贡献", plus, b"lddg", mask),
                                  Layer("负贡献", minus, b"fsub", np.where(minus[:, :, 0], 65535, 0).astype(np.uint16)),
                                  Layer("参考成片", result, visible=False)], result,
                           [("局部有效", mask)])
            doc = PSDImage.open(path)
            self.assertEqual((doc.size, doc.depth, doc.channels), ((30, 24), 16, 4))
            self.assertEqual([(x.name, x.has_mask(), x.is_visible()) for x in doc],
                             [("原图", False, True), ("正贡献", True, True),
                              ("负贡献", True, True), ("参考成片", False, False)])
            self.assertEqual(list(doc.image_resources.get_data(1045)), ["局部有效\0"])
            for index, expected in ((0, base), (1, plus), (2, minus), (3, result)):
                for channel in range(3):
                    raw = doc[index]._channels[channel].get_data(30, 24, 16)
                    np.testing.assert_array_equal(np.frombuffer(raw, dtype=">u2").reshape(24, 30),
                                                  expected[:, :, channel])
            raw_mask = doc[1]._channels[-1].get_data(30, 24, 16)
            np.testing.assert_array_equal(np.frombuffer(raw_mask, dtype=">u2").reshape(24, 30), mask)
            # Independent 16-bit reconstruction checks the layer payloads,
            # while psd-tools' own raster composite runs at 8-bit display depth.
            reconstructed = np.clip(base.astype(np.int32) + plus - minus, 0, 65535).astype(np.uint16)
            np.testing.assert_array_equal(reconstructed, result)
            self.assertAlmostEqual(doc.composite(force=True).getpixel((6, 4))[0],
                                   round(29000 / 257), delta=2)

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_psb_independent_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            image = np.full((2, 30001, 3), 3500, np.uint16)
            path = Path(directory) / "test.psb"
            write_document(path, [Layer("原图", image)], image)
            document = PSDImage.open(path)
            self.assertEqual((document.size, document.version), ((30001, 2), 2))
            raw = document[0]._channels[0].get_data(30001, 2, 16)
            self.assertEqual(np.frombuffer(raw, dtype=">u2").size, 60002)

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_alpha_unicode_names_terminate_in_psd_and_psb(self):
        base = np.full((3, 4, 3), 12000, np.uint16)
        contribution = np.full((3, 4, 3), 2300, np.uint16)
        merged = base + contribution
        first = np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000
        second = np.flip(first, axis=1).copy()
        names = ("银河作用信号", "emission_天鹅_a1b2c3d4_有效蒙版")
        with tempfile.TemporaryDirectory() as directory:
            for psb in (False, True):
                path = Path(directory) / ("alpha.psb" if psb else "alpha.psd")
                write_document(path, [Layer("原图", base), Layer("正贡献", contribution, b"lddg")],
                               merged, list(zip(names, (first, second))), force_psb=psb)
                data = path.read_bytes()
                resource_length = struct.unpack_from(">I", data, 30)[0]
                offset, end = 34, 34 + resource_length
                alpha_resource = None
                while offset < end:
                    self.assertEqual(data[offset:offset + 4], b"8BIM")
                    number = struct.unpack_from(">H", data, offset + 4)[0]
                    size = struct.unpack_from(">I", data, offset + 8)[0]
                    if number == 1045:
                        alpha_resource = data[offset + 12:offset + 12 + size]
                    offset += 12 + size + (size & 1)
                expected = b"".join(struct.pack(">I", len(name.encode("utf-16-be")) // 2 + 1) +
                                    name.encode("utf-16-be") + b"\0\0" for name in names)
                self.assertEqual(alpha_resource, expected)
                doc = PSDImage.open(path)
                self.assertEqual((doc.version, doc.channels, doc.depth), (2 if psb else 1, 5, 16))
                self.assertEqual(list(doc.image_resources.get_data(1045)), [name + "\0" for name in names])
                self.assertEqual([layer.name for layer in doc], ["原图", "正贡献"])
                self.assertEqual([layer.blend_mode.value for layer in doc], [b"norm", b"lddg"])
                np.testing.assert_array_equal(
                    np.frombuffer(doc[1]._channels[0].get_data(4, 3, 16), dtype=">u2").reshape(3, 4),
                    contribution[:, :, 0])
                # Image-data planes follow the layer section, in RGB then Alpha order.
                image_offset = end
                layer_section_length = struct.unpack_from(">Q" if psb else ">I", data, image_offset)[0]
                image_offset += (8 if psb else 4) + layer_section_length
                self.assertEqual(data[image_offset:image_offset + 2], b"\0\0")
                plane_bytes = 3 * 4 * 2
                image_offset += 2 + 3 * plane_bytes
                for expected_mask in (first, second):
                    raw = data[image_offset:image_offset + plane_bytes]
                    np.testing.assert_array_equal(np.frombuffer(raw, dtype=">u2").reshape(3, 4), expected_mask)
                    image_offset += plane_bytes

    def test_tile_builder_keeps_source_and_real_residual(self):
        source = np.full((7, 9, 3), 12000, np.uint16)
        positive = np.full(source.shape, .04, np.float32)
        negative = np.full(source.shape, -.01, np.float32)
        result = np.rint(np.clip(source / 65535 + positive + negative, 0, 1) * 65535).astype(np.uint16)
        def components(tile, *args, **kwargs):
            return {"base": {"image": tile},
                    "银河宽尺度": {"delta": positive[:len(tile)], "mask": np.full(tile.shape[:2], .5, np.float32)},
                    "基础修正": {"delta": negative[:len(tile)], "mask": np.full(tile.shape[:2], .5, np.float32)},
                    "result": {"image": result[:len(tile)]}}
        with tempfile.TemporaryDirectory() as directory, patch(
                "experiments.winter_milky_way.winter_ps.render_components", side_effect=components):
            class Model:
                shape = (7, 9)
            layers, _ = _component_layers(source, result, Model(), {}, None, directory, None)
            current = source.astype(np.int32)
            for layer in layers[1:]:
                amount = np.rint(layer.pixels.astype(np.float32) *
                                  (layer.mask.astype(np.float32) / 65535)[..., None]).astype(np.int32)
                current = np.clip(current + (-amount if layer.blend == b"fsub" else amount), 0, 65535)
            np.testing.assert_array_equal(current.astype(np.uint16), result)
            self.assertTrue(any("银河宽尺度" in x.name for x in layers))
            self.assertTrue(any("基础修正" in x.name for x in layers))
            self.assertTrue(any(np.any((x.mask > 0) & (x.mask < 65535)) for x in layers[1:]))
            for layer in layers[1:]:
                layer.pixels._mmap.close()
                layer.mask._mmap.close()
            del layers
            del layer

    def test_named_emission_regions_remain_separate_without_target_mix(self):
        source = np.full((5, 7, 3), 5000, np.uint16)
        result = source + 1000
        def components(tile, *args, **kwargs):
            d = np.full(tile.shape, 500 / 65535, np.float64)
            m = np.full(tile.shape[:2], .4, np.float32)
            return {"base": {"image": tile}, "发射星云:first": {"delta": d, "mask": m},
                    "发射星云:second": {"delta": d, "mask": m}, "result": {"image": result}}
        settings = {"masks": [{"id": "first", "name": "巴环", "layer": "emission"},
                              {"id": "second", "name": "天鹅", "layer": "emission"}]}
        with tempfile.TemporaryDirectory() as directory, patch(
                "experiments.winter_milky_way.winter_ps.render_components", side_effect=components):
            class Model:
                shape = (5, 7)
            layers, _ = _component_layers(source, result, Model(), settings, None, directory, None)
            self.assertTrue(any("巴环" in layer.name for layer in layers))
            self.assertTrue(any("天鹅" in layer.name for layer in layers))
            for layer in layers[1:]:
                layer.pixels._mmap.close()
                layer.mask._mmap.close()
            del layers
            layer = None

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_more_than_53_selections_keep_tiffs_and_limit_embedded_alpha(self):
        import json
        source = np.full((4, 5, 3), 8000, np.uint16)
        alpha = np.full((4, 5), 30000, np.uint16)
        class Model:
            source_native = source
            shape = (4, 5)
        class Prepared:
            model = Model()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "result"
            folder.mkdir()
            tifffile.imwrite(folder / "result.tif", source, photometric="rgb")
            selections = [(f"范围{i}", alpha) for i in range(54)]
            files = [{"name": name, "file": f"{i}.tif"} for i, (name, _) in enumerate(selections)]
            with patch("experiments.winter_milky_way.winter_ps.export_enhanced", return_value=folder), patch(
                    "experiments.winter_milky_way.winter_ps._write_selections", return_value=(selections, files)), patch(
                    "experiments.winter_milky_way.winter_ps.render_components",
                    side_effect=lambda tile, *a, **k: {"base": {"image": tile}, "result": {"image": tile}}):
                export_photoshop(Prepared(), folder, {})
            manifest = json.loads((folder / "photoshop_layers.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["embedded_alpha_count"], manifest["separate_tiff_count"]), (53, 54))
            self.assertFalse(manifest["alpha_channels"][-1]["embedded_alpha"])
            self.assertEqual(PSDImage.open(folder / manifest["document"]).channels, 56)

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_synthetic_export_contains_effective_tiff_and_editable_layers(self):
        import json
        import cv2
        h, w = 180, 260
        yy, xx = np.mgrid[:h, :w]
        arc = xx - (70 + .6 * yy)
        lum = .08 + .05 * np.exp(-(arc / 34) ** 2) - .018 * np.exp(-((arc - 13) / 9) ** 2)
        source = np.rint(np.clip(np.stack((lum * 1.07, lum, lum * .94), axis=-1), 0, 1) * 65535).astype(np.uint16)
        starless = cv2.GaussianBlur(source, (0, 0), 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.tif"
            tifffile.imwrite(path, source, photometric="rgb")
            model = analyze(source, sky_mask=np.full((h, w), 255, np.uint8), starless=starless)
            selection = np.zeros((h, w), np.uint16)
            selection[30:130, 65:180] = 47000
            local = set_raster(new_mask("测试目标", "emission", (w, h), {"strength": 90}), selection)
            settings = {"scope": "full", "strength": 80, "galaxy": 75, "emission": 65,
                        "masks": [local]}
            folder = export_photoshop(PreparedImage(path, [], model), Path(directory) / "out", settings)
            manifest = json.loads((folder / "photoshop_layers.json").read_text(encoding="utf-8"))
            self.assertLess(sum(manifest["quantization_and_clipping_pixels"].values()), h * w * 3)
            document = PSDImage.open(folder / manifest["document"])
            self.assertEqual(document.depth, 16)
            self.assertFalse(document[-1].is_visible())
            self.assertTrue(any(x.has_mask() and x.is_visible() for x in document[1:-1]))
            effective = [x for x in manifest["alpha_channels"] if "有效蒙版" in x["name"]]
            self.assertEqual(len(effective), 1)
            self.assertTrue(any(x["reference_only"] for x in manifest["alpha_channels"]))
            self.assertEqual(tifffile.imread(folder / effective[0]["file"]).dtype, np.uint16)
            self.assertTrue((folder / "result.tif").exists())
            target = tifffile.imread(folder / "result.tif")
            current = source.astype(np.int32)
            for layer in document[1:-1]:
                rgb = np.stack([np.frombuffer(layer._channels[c].get_data(w, h, 16),
                                              dtype=">u2").reshape(h, w) for c in range(3)], axis=-1)
                mask = np.frombuffer(layer._channels[-1].get_data(w, h, 16),
                                     dtype=">u2").reshape(h, w)
                effective_rgb = np.rint(rgb.astype(np.float32) *
                                        (mask.astype(np.float32) / 65535)[..., None]).astype(np.int32)
                direction = -1 if layer.blend_mode.value == b"fsub" else 1
                current = np.clip(current + direction * effective_rgb, 0, 65535)
            np.testing.assert_array_equal(current.astype(np.uint16), target)
            displayed = np.asarray(document.composite(force=True).convert("RGB"))
            target8 = np.rint(target / 257).astype(np.uint8)
            self.assertLessEqual(int(np.max(np.abs(displayed.astype(np.int16) - target8.astype(np.int16)))), 3)


if __name__ == "__main__":
    unittest.main()
