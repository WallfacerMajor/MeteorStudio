"""Focused regressions for the M4.0 inference and alignment paths."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import sysconfig
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from alignment_star_cache import catalogue, photo_key
from ptgui_local_projection import LocalProjectedSource, projective_mapping, read_projected_roi, render_confirmed_rois


def local_fixture(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    width, height = 760, 600
    yaw = .25
    lens = {"lens": {"params": {"projection": "rectilinear", "focallength": 24, "sensordiagonal": 43.2666}}}
    project = {"hasbeenoptimized": True, "panoramaparams": {"projection": "rectilinear"},
               "globallenses": [lens], "imagegroups": [
                   {"globallens": 0, "size": [width, height],
                    "position": {"params": {"yaw": angle, "pitch": 0, "roll": 0}}} for angle in (0, yaw)]}
    pts = root / "solution.pts"
    pts.write_text(json.dumps({"project": project}), encoding="utf-8")
    # Analytically transform yaw for a one-axis rotation. The expected
    # star positions are independent of the implementation's matrix helper.
    focal = 24 * np.hypot(width, height) / 43.2666
    xy = np.array([(120, 80), (315, 96), (460, 120), (620, 90), (110, 390),
                   (275, 330), (460, 310), (630, 500), (705, 540), (510, 460)], dtype=float)
    xx, yy = ((xy - [(width - 1) / 2, (height - 1) / 2]) / focal).T
    sine, cosine = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
    depth = cosine - sine * xx
    shifted = focal * (np.column_stack((cosine * xx + sine, yy)) / depth[:, None]) + [
        (width - 1) / 2, (height - 1) / 2]
    held_out = list(zip(xy, shifted))
    rgb = np.full((height, width, 3), (1700, 1900, 2200), dtype=np.uint16)
    rgb[290:295, 310:470] += 29503
    rgb[460:464, 78:110] += 15007
    source = root / "source.tif"
    base = root / "base.tif"
    tifffile.imwrite(source, rgb, photometric="rgb", rowsperstrip=64)
    tifffile.imwrite(base, np.full_like(rgb, (1700, 1900, 2200)), photometric="rgb")
    track = {"track_index": 0, "start_normalized": [312 / (width - 1), 292 / (height - 1)],
             "end_normalized": [467 / (width - 1), 292 / (height - 1)], "score": 100}
    return source, base, pts, project, track, held_out


class M40InferenceAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="m40-inference-alignment-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        environment = patch.dict(os.environ, {
            "METEOR_CACHE_DIR": str(self.root / "cache"), "METEOR_CACHE_CONFIG": str(self.root / "cache-settings.json"),
            "METEOR_CACHE_MIN_FREE_GB": "0", "METEOR_CACHE_DISABLE": "0",
            "METEOR_RUNTIME_LOG": str(self.root / "runtime.log"),
        })
        environment.start()
        self.addCleanup(environment.stop)

    def test_bundle_abi_rejects_conflicting_native_runtime(self):
        from build_windows_qt import _verify_directml_bundle
        from inference_runtime import _NATIVE_FILES, local_directml

        runtime = self.root / ".local-inference-runtime" / "dml"
        source = runtime / "onnxruntime" / "capi"
        internal = self.root / "installation" / "_internal"
        target = internal / "onnxruntime" / "capi"
        source.mkdir(parents=True)
        target.mkdir(parents=True)
        (source.parent / "__init__.py").touch()
        version = f"cp{sys.version_info.major}{sys.version_info.minor}"
        abi = f"{version}{getattr(sys, 'abiflags', '')}"
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        distribution = runtime / "onnxruntime_directml-0.0.dist-info"
        distribution.mkdir()
        (distribution / "WHEEL").write_text(f"Tag: {version}-{abi}-{platform}", encoding="utf-8")
        for name in _NATIVE_FILES:
            (source / name).write_bytes(name.encode())
            (target / name).write_bytes(name.encode())
        self.assertEqual(local_directml(self.root), runtime)
        with patch("inference_runtime.sysconfig.get_platform", return_value="other"):
            with self.assertRaisesRegex(ValueError, "ABI"):
                local_directml(self.root)
        duplicate = internal / "DirectML.dll"
        duplicate.write_bytes((source / duplicate.name).read_bytes())
        _verify_directml_bundle(internal.parent, runtime)
        self.assertFalse(duplicate.exists())
        (target / "onnxruntime_pybind11_state.pyd").write_bytes(b"wrong ABI")
        with self.assertRaisesRegex(RuntimeError, "do not match"):
            _verify_directml_bundle(internal.parent, runtime)

    def test_composite_retries_cpu_after_gpu_inference_error(self):
        import pretrained_detection as detection
        import screening_inference_backend as backend

        image = np.full((32, 32, 3), 32, np.uint8)
        mask = np.full((32, 32), 255, np.uint8)
        dml = SimpleNamespace(backend=SimpleNamespace(device="DmlExecutionProvider"))
        cpu = SimpleNamespace(backend=SimpleNamespace(device="CPUExecutionProvider"))
        version = ("m40-test-weights",)
        calls = []

        def predict(_rgb, model, **_):
            calls.append(model.backend.device)
            if model is dml:
                raise RuntimeError("simulated GPU device loss")
            return SimpleNamespace(proposals=())

        with patch.dict(sys.modules, {"metdetpy_inference": SimpleNamespace(YOLOModel=lambda *_a, **_k: cpu)}), \
                patch.dict(os.environ, {"METEOR_CACHE_DISABLE": "1"}), \
                patch.object(detection, "_asset_version", return_value=version), \
                patch.object(detection, "_verified", return_value=self.root / "fake.onnx"), \
                patch.object(detection, "_meteor_gpu_net", None), \
                patch.object(detection, "_meteor_net", None), \
                patch.object(detection, "_meteor_net_version", None), \
                patch.object(detection, "_meteor_cache", detection.OrderedDict()), \
                patch.object(detection, "predict_meteor", side_effect=predict), \
                patch.object(backend, "requested_provider", return_value="DmlExecutionProvider"), \
                patch.object(backend, "create_screening_model", return_value=(dml, dml.backend.device)), \
                patch.object(backend, "mark_dml_unavailable") as disable:
            result = detection.detect_pretrained(image, mask, prefer_directml=True)
        self.assertIsInstance(result, detection.PretrainedTrails)
        self.assertEqual(calls, ["DmlExecutionProvider", "CPUExecutionProvider"])
        disable.assert_called_once()

    def test_cancelled_composite_batch_does_not_open_inference(self):
        from studio_qt.modules import composite_module

        stop = Event()
        stop.set()
        for disabled in ("0", "1"):
            with self.subTest(disabled=disabled), patch.dict(os.environ, {"METEOR_SCREENING_DISABLE_DML": disabled}), \
                    patch.object(composite_module, "FrameCache") as decode, \
                    patch.object(composite_module, "detect_source") as detect:
                found, errors, _ = composite_module._detect_photos({"source": "base"}, stop, lambda *_: None)
                self.assertEqual(found, {"source": []})
                self.assertEqual(errors, [])
                decode.assert_not_called()
                detect.assert_not_called()

    def test_star_cache_hits_persisted_bytes_and_rejects_changed_middle(self):
        source = self.root / "content.tif"
        content = bytearray(1024 * 1024)
        source.write_bytes(content)
        calls = []
        before = source.stat()
        previous_key = photo_key(source, "extractor-v1", ("proxy-v1", .25))

        def run(filename, extractor="extractor-v1"):
            proxy = self.root / filename

            def prepare():
                calls.append(filename)
                proxy.write_bytes(np.random.default_rng(0).bytes(800_000))
                return np.array([[1., 2.], [3., 4.]], np.float32), {"size": [5, 6]}

            return catalogue(source, extractor, ("proxy-v1", .25), (proxy,), prepare)

        self.assertFalse(run("first.png")[2])
        self.assertTrue(run("second.png")[2])
        self.assertEqual((self.root / "first.png").read_bytes(), (self.root / "second.png").read_bytes())
        self.assertEqual(calls, ["first.png"])
        content[len(content) // 2 + 17] = 1
        source.write_bytes(content)
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(before.st_mtime_ns, source.stat().st_mtime_ns)
        self.assertNotEqual(previous_key, photo_key(source, "extractor-v1", ("proxy-v1", .25)))
        self.assertFalse(run("third.png")[2])
        self.assertFalse(run("fourth.png", "extractor-v2")[2])

    def test_local_projection_validates_held_out_and_recovers_outside_patch(self):
        source, _, pts, project, track, stars = local_fixture(self.root)
        invalid = [(first, second + 5) for first, second in stars]
        with self.assertRaisesRegex(ValueError, "误差过大"):
            render_confirmed_rois(pts, source, [track], invalid, self.root / "bad.tif")
        self.assertFalse(list(self.root.glob("bad*")))
        target, mapped, report = render_confirmed_rois(pts, source, [track], stars, self.root / "local.tif")
        self.assertLess(report["p90_px"], 1e-9)
        self.assertEqual(mapped[0]["track_index"], 0)
        local = LocalProjectedSource.open(target)
        (width, height), size, matrix = projective_mapping(project)
        full = read_projected_roi(source, (0, 0, width, height), size, np.linalg.inv(matrix))
        box = tuple(report["patches"][0]["box"])
        x0, y0, x1, y1 = box
        with patch("ptgui_local_projection.read_projected_roi", wraps=read_projected_roi) as sampler:
            np.testing.assert_array_equal(local.read(box), full[y0:y1, x0:x1])
            sampler.assert_not_called()
            np.testing.assert_array_equal(local.read((20, 450, 100, 480)), full[450:480, 20:100])
            self.assertEqual(sampler.call_count, 1)
        self.assertEqual(local.dtype, np.uint16)
        self.assertLess(target.stat().st_size, tifffile.imread(source).nbytes)

    def test_local_composite_preview_and_uint16_export_match_full_material(self):
        from studio_qt.modules.composite_engine import CompositePreview, FrameCache, MeteorLayer, Stroke, export_layers

        source, base, pts, project, track, stars = local_fixture(self.root / "inputs")
        target, mapped, _ = render_confirmed_rois(pts, source, [track], stars, self.root / "inputs" / "local.tif")
        (width, height), size, matrix = projective_mapping(project)
        full = self.root / "inputs" / "full.tif"
        tifffile.imwrite(full, read_projected_roi(source, (0, 0, width, height), size, np.linalg.inv(matrix)),
                         photometric="rgb")
        clean = tifffile.imread(base)
        files = {}
        patches = {}
        for path in (target, full):
            path = str(path)
            stroke = Stroke([tuple(mapped[0][key]) for key in ("aligned_start_normalized", "aligned_end_normalized")],
                            11, 4, source_mode="aligned")
            outside = Stroke([(81 / (width - 1), 462 / (height - 1)), (105 / (width - 1), 462 / (height - 1))],
                             9, 3, source_mode="aligned")
            layers = [MeteorLayer.create(path, item) for item in (stroke, outside)]
            view = CompositePreview(str(base), [path], {path: str(source)}, FrameCache(), 0)
            preview = view.compose(layers, (61, 260, 485, 483), cancelled=Event())
            patches[path] = preview
            snapshot = {"sources": [path], "base_paths": [str(base)], "mode": "combined",
                        "layers": [asdict(layer) for layer in layers],
                        "originals": {path: str(source)}, "base_exposure": 0}
            result = export_layers(snapshot, self.root / ("export-" + Path(path).stem),
                                   {"tiff": True, "jpg": False, "annotated": False}, None)
            output, = result["tiff"]
            files[path] = tifffile.imread(output)
        actual, expected = files.values()
        self.assertEqual(actual.dtype, np.uint16)
        np.testing.assert_array_equal(actual, expected)
        a, b = patches.values()
        np.testing.assert_array_equal(a, b)
        self.assertGreater(int(actual[292, 390, 0]), int(clean[292, 390, 0]) + 5000)
        self.assertGreater(int(actual[462, 99, 0]), int(clean[462, 99, 0]) + 5000)

    def test_qt_handoff_uses_projected_canvas_coordinates(self):
        from PySide6.QtCore import QSettings
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from studio_qt.app import MainWindow
        from studio_qt.tests.acceptance_driver import click, wait_for

        app = QApplication.instance() or QApplication([])
        source, base, pts, _, track, stars = local_fixture(self.root / "inputs")
        target, mapped, meta = render_confirmed_rois(pts, source, [track], stars, self.root / "inputs" / "local.tif")
        window = MainWindow(autosave_path=self.root / "autosave.json",
                            settings=QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat),
                            restore_autosave=False)
        try:
            window.resize(1280, 800)
            window.show()
            click(window.tabs["alignment"])
            alignment = window.alignment
            width, height = meta["canvas_size"]
            scene_size = (width, height)
            pts_px = [value * ((width - 1) if index % 2 == 0 else (height - 1))
                      for index, value in enumerate(track["start_normalized"] + track["end_normalized"])]
            alignment.import_screening([{"path": str(source), "tracks": [pts_px], "segments": [pts_px],
                                         "width": width, "height": height}], str(base), scene_size)
            results = {"base_layer": str(base), "base_size": scene_size,
                       "items": [{"source": str(source), "output_layer": str(target), "output_size": scene_size,
                                  "aligned_tracks": mapped, "aligned_offset_xy": meta["patches"][0]["aligned_offset_xy"],
                                  "status": "已局部对齐"}]}
            alignment._install_result(pts.parent, 0, results)
            alignment._refresh()
            alignment._show_current()
            wait_for(lambda: alignment.canvas.image_size == scene_size, "native patch placement")
            click(alignment.handoff_button)
            wait_for(lambda: window.pages.currentWidget() is window.composite and window.composite.preview is not None,
                     "projected patch was not handed to composition")
            layer, = window.composite.layers
            self.assertEqual(layer.source, str(target))
            self.assertEqual(layer.primary.source_mode, "aligned")
            self.assertEqual(window.composite.originals[layer.source], str(source))
            self.assertIn(layer.source, window.composite.preview.local_sources)
            np.testing.assert_allclose(layer.primary.points, [mapped[0]["aligned_start_normalized"],
                                                              mapped[0]["aligned_end_normalized"]], atol=1e-9)
            QTest.qWait(1300)
            self.assertEqual(window.composite.canvas.image_size, scene_size)
        finally:
            with patch.object(window, "_confirm_replace", return_value=True):
                window.close()
            for module in window.modules.values():
                executor = getattr(module, "_preview_executor", None)
                if executor is not None:
                    executor.shutdown(wait=True)
            window.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
