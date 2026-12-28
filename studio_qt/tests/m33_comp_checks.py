"""Focused M3.3 composite interactions and original-depth export checks."""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from panorama_ps_layers import _make_item
from studio_qt.modules import composite_module
from studio_qt.modules.composite_engine import FrameCache
from studio_qt.modules.composite_module import CompositeModule


class CompositeM33Checks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, {
            "METEOR_CACHE_CONFIG": str(self.root / "cache.json"),
            "METEOR_COMPOSITE_CACHE_DIR": str(self.root / "patches"),
            "METEOR_CACHE_DISABLE": "0",
            "METEOR_CACHE_MIN_FREE_GB": "0",
        })
        environment.start()
        self.addCleanup(environment.stop)
        inputs = self.root / "inputs"
        inputs.mkdir()
        self.base, self.first, self.second = [str(inputs / f"{name}.tif") for name in ("base", "one", "two")]
        sky = np.full((256, 384, 3), 3000, dtype=np.uint16)
        for x, y in ((55, 55), (330, 45), (81, 223), (318, 212)):
            sky[y-1:y+2, x-1:x+2] = 40000
        tifffile.imwrite(self.base, sky, photometric="rgb", rowsperstrip=32)
        sky[126:130, 90:300] = 46000
        tifffile.imwrite(self.first, sky, photometric="rgb", rowsperstrip=32)
        sky[82:88, 120:230] = 49000
        tifffile.imwrite(self.second, sky, photometric="rgb", rowsperstrip=32)
        self.module = CompositeModule()
        self.errors = []
        self.module._render_error = self.errors.append
        self.module.resize(1050, 670)
        self.module.show()
        self.addCleanup(self._close)

    def _close(self):
        self.module.shutdown()
        self.module.close()
        self.module.deleteLater()
        QTest.qWait(40)

    def _wait(self, predicate):
        for _ in range(200):
            if predicate():
                return
            QTest.qWait(20)
        self.assertTrue(predicate(), repr(self.errors))

    def _import(self, *, panorama=False, second=False):
        records = [{"path": self.first, "tracks": [(90, 128, 299, 128)], "width": 384, "height": 256}]
        if second:
            records.append({"path": self.second, "tracks": [(120, 85, 230, 85)], "width": 384, "height": 256})
        self.module.import_screening(records, self.base, (384, 256))
        if panorama:
            self.module.set_mode("panorama")
        if self.module._initial_request is not None:
            self.module._initial_request[2].result(timeout=15)
        self._wait(lambda: self.module.canvas.image_size == (384, 256) and self.module.preview is not None)

    def _click(self, canvas, point, modifier=Qt.KeyboardModifier.NoModifier):
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, modifier, canvas.widget_point(point).toPoint())

    def test_detection_reads_shared_base_once(self):
        reads = []
        frame = FrameCache.frame

        def recording(instance, filename, *args, **kwargs):
            reads.append(filename)
            return frame(instance, filename, *args, **kwargs)

        with patch.object(FrameCache, "frame", recording), patch.object(composite_module, "detect_source",
                                                                       return_value=[]):
            _, errors, _ = composite_module._detect_photos(
                {self.first: self.base, self.second: self.base}, Event(), lambda *_: None)
        self.assertFalse(errors)
        self.assertEqual(reads.count(self.base), 1)

    def test_clean_handoff_masks_sync_exposure_and_deferred_patches(self):
        with patch.object(composite_module, "image_info", side_effect=AssertionError("UI header read")):
            self._import(second=True)
        self.assertEqual(self.module.base_paths, [self.base])
        self.assertNotIn(self.base, self.module.sources)
        canvas = self.module.canvas
        self.assertFalse(canvas._overlay)
        QTest.keyClick(canvas, Qt.Key.Key_M)
        self.assertEqual(len(canvas._overlay), 2)
        source, target = self.module.layers
        self.module._select({source.id})
        slider = self.module.fields["brightness_override"][0]
        clean, preview = self.module.preview.clean, self.module.preview
        with patch.object(preview.patch_store, "put_many", wraps=preview.patch_store.put_many) as writes:
            QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
            slider.setValue(160)
            QTest.qWait(350)
            self.assertTrue(self.module._slider_before)
            self.assertFalse(canvas._overlay)
            self.assertEqual(writes.call_count, 0)
            QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
            self._wait(lambda: writes.call_count > 0)
        self.assertEqual(len(canvas._overlay), 2)
        self.module._select({source.id})
        QTest.mouseClick(self.module.sync_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.module._get(target.id).primary.brightness_override, 160)
        self.assertTrue(self.module.undo())
        self.assertIsNone(self.module._get(target.id).primary.brightness_override)
        with patch.object(FrameCache, "frame", side_effect=AssertionError("exposure reread")):
            self.module.exposure_slider.setValue(10)
        self.assertIs(self.module.preview.clean, clean)
        self.assertIs(self.module.preview, preview)
        self.assertEqual(canvas._image.pixelColor(12, 12).red(), 6000 >> 8)

    def test_dual_canvas_pending_points_and_residual(self):
        self._import(panorama=True)
        QTest.mouseClick(self.module.start_anchors_button, Qt.MouseButton.LeftButton)
        left, right = self.module.anchor_source_canvas, self.module.anchor_base_canvas
        self._wait(lambda: left.isVisible() and right.isVisible() and right.image_size[0])
        original_zoom = right.zoom
        left.set_zoom(left.zoom * 1.12)
        self.assertEqual(right.zoom, original_zoom)
        for index, star in enumerate(((55, 55), (330, 45), (81, 223), (318, 212)), 1):
            self._click(left, star)
            self.assertEqual(left._anchor_points[-1][1], f"{index}?")
            self._click(right, star)
            self.assertEqual(right._anchor_points[-1][1], str(index))
        self.assertIn("可应用", self.module.anchor_status.text())
        self.assertIn("偏差", self.module.anchor_status.text())
        QTest.mouseClick(self.module.anchor_apply, Qt.MouseButton.LeftButton)
        self.assertTrue(self.module.canvas.isVisible())
        self.assertIn(self.first, self.module.panorama_placements)
        self.assertTrue(self.module.can_export())
        self.module.set_tool("anchor")
        QTest.keyClick(left, Qt.Key.Key_Escape)
        self.assertTrue(self.module.canvas.isVisible())

    def test_panorama_restore_handles_a_preview_already_completed_on_submit(self):
        self._import(panorama=True)
        state = json.loads(json.dumps(self.module.dump_state()))

        def immediate(work, *args, **kwargs):
            future = Future()
            future.set_result(work(*args, **kwargs))
            return future

        with patch.object(self.module._preview_executor, "submit", side_effect=immediate):
            self.module.load_state(state)
        canvas = self.module.canvas
        self._wait(lambda: self.module._initial_request is None and canvas.image_size == (384, 256))
        self.assertEqual(canvas._image.pixelColor(12, 12).red(), 3000 >> 8)

    def test_automatic_review_and_erasures_reach_tiff_black_layer_and_psb(self):
        self._import(panorama=True)
        track_id = self.module.layers[0].id
        patch_path = self.root / "projected.tif"
        tifffile.imwrite(patch_path, tifffile.imread(self.first), photometric="rgb", rowsperstrip=32)
        placement = {
            "id": track_id, "geometry_status": "verified", "visibility_status": "unknown",
            "aligned_rgb16": str(patch_path), "aligned_offset_xy": [0, 0], "aligned_size": [384, 256],
            "target_polyline_xy": [[90, 128], [299, 128]],
            "alignment_homography": np.eye(3).tolist(), "residual_px": 1.1,
        }
        baseline = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (
            self.base, self.first, self.second)}
        with patch("panorama_relative_alignment.solve_relative_alignment",
                   return_value={"tracks": [placement]}) as solve:
            QTest.mouseClick(self.module.auto_panorama_button, Qt.MouseButton.LeftButton)
            self._wait(lambda: self.module._panorama_job is None and track_id in self.module.panorama_automatic)
            self.assertEqual(solve.call_count, 1)
        self.assertFalse(self.module.can_export())
        self.assertIn("待核对可见", self.module.layer_list.itemWidget(self.module.layer_list.item(0)).toolTip())
        canvas = self.module.canvas
        self.assertGreater(canvas._image.pixelColor(180, 128).red(), 100)
        self.module._select({track_id})
        QTest.mouseClick(self.module.confirm_target, Qt.MouseButton.LeftButton)
        self.assertTrue(self.module.can_export())
        self.module.set_tool("erase")
        self._click(canvas, (180, 128))
        self.assertEqual(canvas._image.pixelColor(180, 128).red(), 3000 >> 8)
        self.assertGreater(canvas._image.pixelColor(150, 128).red(), 100)
        self.assertTrue(self.module.undo())
        self.assertGreater(canvas._image.pixelColor(180, 128).red(), 100)
        self.assertTrue(self.module.redo())
        self.module.set_view("material")
        self.module.set_tool("paint")
        self._click(canvas, (240, 128), Qt.KeyboardModifier.AltModifier)
        self.module.load_state(json.loads(json.dumps(self.module.dump_state())))
        self.module.set_view("blend")
        if self.module._initial_request is not None:
            self.module._initial_request[2].result(timeout=15)
        self._wait(lambda: self.module.preview is not None and canvas.image_size == (384, 256))
        self.assertEqual(canvas._image.pixelColor(240, 128).red(), 3000 >> 8)
        snapshot = self.module.export_snapshot()
        directory = self.root / "output"
        directory.mkdir()
        result = self.module.export(snapshot, directory, {"meteor_layer": True, "photoshop_layers": True})
        merged = tifffile.imread(result["tiff"][0])
        black = tifffile.imread(result["meteor_layer"][0])
        self.assertEqual(merged.dtype, np.uint16)
        for x in (180, 240):
            self.assertEqual(merged[128, x, 0], 3000)
            self.assertEqual(black[128, x, 0], 0)
        self.assertGreater(black[128, 150, 0], 20000)
        self.assertEqual(Path(result["psb"][0]).read_bytes()[:6], b"8BPS\x00\x02")
        item = _make_item(snapshot["panorama_tracks"][track_id], merged.shape, 0., self.base)
        x0, y0, _, _ = item["box"]
        self.assertEqual(item["mask"][128-y0, 180-x0], 0)
        self.assertEqual(item["mask"][128-y0, 240-x0], 0)
        self.assertGreater(item["mask"][128-y0, 150-x0], 0)
        self.assertEqual(baseline, {path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                    for path in baseline})

    def test_pts_generation_and_automatic_solver_routing(self):
        self._import(panorama=True)
        pts = self.root / "panorama.pts"
        pts.write_text('{"project":{}}', encoding="utf-8")
        before = pts.read_bytes()
        generated = self.root / "generated.tif"
        tifffile.imwrite(generated, tifffile.imread(self.base), photometric="rgb", rowsperstrip=32)
        track_id = self.module.layers[0].id
        with patch.object(self.module, "_panorama_work_path", return_value=self.root / "work"), patch(
                "panorama_pts_canvas.generate_base_from_pts", return_value={
                    "base_path": str(generated), "base_size": [384, 256]}) as generator, patch(
                "panorama_alignment.solve_panorama_alignment", return_value={"tracks": [{
                    "id": track_id, "geometry_status": "review", "reason": "未通过局部实星校验",
                }]}) as solver:
            with patch("studio_qt.modules.composite_module.QFileDialog.getOpenFileName",
                       return_value=(str(pts), "PTGui 工程 (*.pts)")):
                QTest.mouseClick(self.module.panorama_pts_button, Qt.MouseButton.LeftButton)
            QTest.mouseClick(self.module.generate_panorama_button, Qt.MouseButton.LeftButton)
            if self.module._panorama_job is not None:
                self.module._panorama_job[1].result(timeout=10)
            self._wait(lambda: self.module.base_paths == [str(generated)])
            self.assertEqual(generator.call_args.args, (str(pts), self.root / "work"))
            QTest.mouseClick(self.module.auto_panorama_button, Qt.MouseButton.LeftButton)
            if self.module._panorama_job is not None:
                self.module._panorama_job[1].result(timeout=10)
            self._wait(lambda: track_id in self.module.panorama_automatic)
            self.assertEqual(solver.call_args.args[:3], (str(generated), str(pts), self.first))
        self.assertIn("未通过局部实星校验",
                      self.module.layer_list.itemWidget(self.module.layer_list.item(0)).toolTip())
        self.assertEqual(pts.read_bytes(), before)
