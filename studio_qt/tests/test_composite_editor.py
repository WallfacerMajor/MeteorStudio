"""Original-pixel and Qt pointer regressions for the composite workspace."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

if sys.platform == "win32":
    import ctypes

    for dependency in ("icuuc.dll", "icuin.dll"):
        path = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / dependency
        if path.is_file():
            ctypes.WinDLL(str(path))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton

from meteor_composer_core import Stroke
from studio_qt.modules.composite_module import CompositeModule
from studio_qt.modules.composite_cache import NAMESPACE, patch_store
from studio_qt.modules.composite_engine import CompositePreview, layer_crop, layer_frame
from studio_qt.modules import composite_module
from studio_qt.widgets.filmstrip import ThumbnailTask


LEFT = Qt.MouseButton.LeftButton
CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier
NONE = Qt.KeyboardModifier.NoModifier


class CompositeCacheTests(unittest.TestCase):
    def test_only_panorama_thumbnails_read_source_when_patch_is_missing(self):
        with patch("studio_qt.modules.composite_cache.patch_store", return_value=Mock(reason="ready")), \
                patch("studio_qt.modules.composite_cache.cached_thumbnail", return_value=None):
            for panorama in (False, True):
                key = ("source.tif", None, None, True, 0, panorama)
                signals = Mock()
                image = QImage(16, 12, QImage.Format.Format_RGB888)
                task = ThumbnailTask(key, signals, None, True, panorama)
                with patch.object(task, "_read_thumbnail", return_value=image) as decode:
                    task.run()
                self.assertEqual(decode.call_count, int(panorama))
                delivered = signals.ready.emit.call_args.args[1]
                self.assertEqual(delivered.isNull(), not panorama)

    def test_preview_and_filmstrip_initialize_one_writable_store(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "METEOR_CACHE_CONFIG": str(Path(directory) / "settings.json"),
            "METEOR_COMPOSITE_CACHE_DIR": str(Path(directory) / "patches"),
            "METEOR_CACHE_DISABLE": "0", "METEOR_CACHE_MIN_FREE_GB": "0",
        }):
            gate = Barrier(8)

            def open_store(_):
                gate.wait(timeout=5)
                return patch_store()

            with ThreadPoolExecutor(max_workers=8) as executor:
                stores = list(executor.map(open_store, range(8)))
            store = stores[0]
            self.assertTrue(all(item is store for item in stores))
            self.assertEqual(store.reason, "ready")
            self.assertTrue(store.put(NAMESPACE, "first-preview", b"patch"))
            self.assertEqual(patch_store().get(NAMESPACE, "first-preview"), b"patch")
            long_trail = b"p" * 4_511_232
            self.assertTrue(store.put(NAMESPACE, "long-trail", long_trail))
            self.assertEqual(store.get(NAMESPACE, "long-trail"), long_trail)


class CompositeEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.base = np.full((340, 530, 3), 2300, np.uint16)
        self.base[..., 1] += np.arange(530, dtype=np.uint16)[None, :]
        self.clean = self.write(self.inputs / "base.tif", self.base)
        first = self.base.copy()
        first[63:67, 30:135] += 24000
        first[186:190, 300:426] += 18000
        self.first = self.write(self.inputs / "first.tif", first)
        second = self.base.copy()
        second[238:242, 55:214] += 34000
        self.second = self.write(self.inputs / "second.tif", second)
        self.module = CompositeModule()
        self.module.resize(1050, 670)
        self.module.show()
        QTest.qWait(25)
        self.module.set_sources([self.first])
        self.module.set_base_paths(self.clean)
        self.canvas = self.module.canvas

    def tearDown(self):
        self.module.load_state({})
        self.module.close()
        self.module.deleteLater()
        QTest.qWait(15)
        self.tempdir.cleanup()

    @staticmethod
    def write(path, pixels):
        tifffile.imwrite(path, pixels, photometric="rgb")
        return path

    def drag(self, *points, modifier=NONE):
        start, *moves = [self.canvas.widget_point(point).toPoint() for point in points]
        QTest.mousePress(self.canvas, LEFT, modifier, start)
        for point in moves:
            QTest.mouseMove(self.canvas, point)
        QTest.mouseRelease(self.canvas, LEFT, modifier, moves[-1] if moves else start)
        QApplication.processEvents()

    def pixel(self, x, y):
        return self.canvas._image.pixelColor(x, y).red()

    def test_paint_union_shift_alt_and_transform_erase_undo_keep_updates_local(self):
        QTest.keyClick(self.canvas, Qt.Key.Key_B)
        self.assertEqual(self.module.view, "blend")
        QTest.mouseClick(self.module.paint_new, LEFT)
        self.assertEqual(self.module.view, "material")
        self.drag((30, 65), (73, 65))
        self.drag((67, 65), (101, 65))
        self.assertEqual(len(self.module.layers), 1)
        self.drag((135, 65), modifier=SHIFT)
        self.drag((80, 64), (81, 71))
        layer = self.module.layers[0]
        self.assertEqual(len(layer.strokes), 4)
        self.assertTrue(np.any(layer_crop(layer, 530, 340)[1] > .9))
        self.drag((303, 188), (422, 188))
        self.assertEqual(len(self.module.layers), 2)

        self.module.set_view("blend")
        QTest.keyClick(self.canvas, Qt.Key.Key_V)
        self.drag((75, 65))
        self.assertEqual(self.module._selected, {layer.id})
        self.assertGreater(self.pixel(100, 65), self.pixel(100, 110) + 40)
        rois = []
        self.module.roiUpdated.connect(rois.append)
        with patch.object(CompositePreview, "__init__", side_effect=AssertionError("full rebuild")):
            self.drag((72, 64), (72, 109))
            moved = self.module.layers[0]
            self.assertGreater(moved.primary.offset_y, 42)
            self.assertGreater(self.pixel(100, 110), self.pixel(100, 65) + 40)
            QTest.keyClick(self.canvas, Qt.Key.Key_B)
            self.drag((93, 110), (99, 110), modifier=ALT)
            self.assertTrue(self.module.layers[0].strokes[-1].erase)
            self.drag((94, 110), (98, 110))
            self.assertFalse(self.module.layers[0].strokes[-1].erase)
            before = len(self.module.layers[0].strokes)
            self.drag((210, 252), (235, 252))
            self.assertEqual(len(self.module.layers[0].strokes), before)
            self.assertTrue(self.module.undo())
            self.assertTrue(self.module.layers[0].strokes[-1].erase)
            self.assertTrue(self.module.redo())
            self.assertFalse(self.module.layers[0].strokes[-1].erase)
            self.module.fields["brightness_override"][0].setValue(160)
            self.assertEqual(self.module.layers[0].primary.brightness_override, 160)
            self.assertIsNone(self.module.layers[1].primary.brightness_override)
            self.assertTrue(self.module.undo())
            self.assertIsNone(self.module.layers[0].primary.brightness_override)
            self.assertTrue(self.module.redo())
            last = len(rois)
            QTest.qWait(1350)
            self.assertEqual(len(rois), last)
        self.assertGreater(len(rois), 5)
        self.assertTrue(all(0 < (x1 - x0) * (y1 - y0) < 530 * 340 // 3
                            for x0, y0, x1, y1 in rois))

    def test_layers_undo_project_roundtrip_and_two_separate_exports(self):
        other_bases = self.root / "clean"
        other_bases.mkdir()
        for path in self.first, self.second:
            self.write(other_bases / path.name, self.base)
        self.module.import_screening([
            {"path": str(self.first), "tracks": [[35, 65, 129, 65], [307, 188, 415, 188]]},
            {"path": str(self.second), "tracks": [[62, 240, 207, 240]]},
        ])
        self.assertEqual(len(self.module.layers), 3)
        self.assertTrue(all(not layer.locked for layer in self.module.layers))
        self.module.set_view("blend")
        layer = self.module.layers[0]
        item = self.module.layer_list.item(0)
        row = self.module.layer_list.itemWidget(item)
        visible = row.findChild(QToolButton, "compositeLayer_visible")
        QTest.mouseClick(visible, LEFT)
        self.assertFalse(self.module.layers[0].visible)
        self.assertTrue(self.module.undo())
        self.assertTrue(self.module.layers[0].visible)
        self.module._toggle_layer(layer.id, "locked")
        self.module._toggle_layer(self.module.layers[1].id, "locked")
        for index, modifier in ((0, NONE), (1, CTRL)):
            rect = self.module.layer_list.visualItemRect(self.module.layer_list.item(index))
            point = rect.center()
            QTest.mouseClick(self.module.layer_list.viewport(), LEFT, modifier, point)
        self.assertEqual(len(self.module._selected), 2)
        self.assertTrue(self.module.unlock_button.isVisible())
        QTest.mouseClick(self.module.unlock_button, LEFT)
        self.assertTrue(all(not layer.locked for layer in self.module.layers))
        self.module.fields["brightness_override"][0].setValue(150)
        self.assertEqual([item.primary.brightness_override for item in self.module.layers], [150, 150, None])
        self.module.output_mode.setCurrentIndex(1)
        self.module.set_base_paths(other_bases)
        state = json.loads(json.dumps(self.module.dump_state()))
        self.module.load_state(state)
        self.assertEqual(json.loads(json.dumps(self.module.dump_state())), state)
        self.assertTrue(self.module.can_export())
        paths = [*self.inputs.glob("*.tif"), *other_bases.glob("*.tif")]
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        result = self.module.export(self.module.export_snapshot(), self.root / "results",
                                    {"jpg": True, "annotated": True, "tiff": True})
        folder = result["directory"]
        self.assertEqual(len(result["tiff"]), 2)
        self.assertEqual(len(result["jpg"]), 2)
        for path, x, y in ((self.first, 80, 65), (self.second, 100, 240)):
            rendered = tifffile.imread(folder / "final_tiff" / path.name)
            self.assertEqual(rendered.dtype, np.uint16)
            self.assertGreater(int(rendered[y, x, 0]), int(self.base[y, x, 0]) + 1000)
            self.assertTrue(np.array_equal(rendered[-10:, -10:], self.base[-10:, -10:]))
            self.assertTrue((folder / "final_jpg" / f"{path.stem}.jpg").is_file())
            self.assertTrue((folder / "final_jpg" / f"{path.stem}_来源标注.jpg").is_file())
        self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths], hashes)

    def test_transform_handles_cursor_temporary_comparison_and_diameter(self):
        self.module.set_view("material")
        self.module.set_tool("paint")
        self.drag((30, 65), (126, 65))
        self.module.set_view("blend")
        self.module.set_tool("move")
        original = self.module.layers[0]
        zoom = self.canvas.zoom
        initial = layer_frame(original, 530, 340, zoom)
        right = initial["right"]
        self.drag(right, (right[0] + 45, right[1]))
        stretched = self.module.layers[0]
        updated = layer_frame(stretched, 530, 340, zoom)
        self.assertGreater(stretched.primary.length_scale, 1.2)
        self.assertTrue(np.allclose(updated["left"], initial["left"], atol=1.25))
        top = updated["top"]
        self.drag(top, (top[0], top[1] - 15))
        broader = self.module.layers[0]
        self.assertGreater(broader.primary.width_scale, 1.2)
        frame = layer_frame(broader, 530, 340, zoom)
        handle = frame["rotate"]
        self.drag(handle, (handle[0] + 28, handle[1] + 8))
        self.assertGreater(abs(self.module.layers[0].primary.rotation), 5)
        self.assertTrue(self.module.undo())
        self.assertEqual(self.module.layers[0], broader)
        self.assertTrue(self.module.redo())
        self.module.set_tool("paint")
        QTest.keyPress(self.canvas, Qt.Key.Key_H)
        QTest.qWait(230)
        self.assertTrue(self.canvas._hide)
        QTest.keyRelease(self.canvas, Qt.Key.Key_H)
        self.assertFalse(self.canvas._hide)
        self.assertEqual(self.module.tool, "paint")
        QTest.keyPress(self.canvas, Qt.Key.Key_Backslash)
        self.assertTrue(self.canvas._flash_comparison)
        QTest.keyRelease(self.canvas, Qt.Key.Key_Backslash)
        self.assertFalse(self.canvas._flash_comparison)

        start = self.canvas.widget_point((70, 66))
        end = start + QPointF(59, 0)
        button = LEFT if sys.platform == "darwin" else Qt.MouseButton.RightButton
        mods = ALT | Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else ALT
        before = self.module.brush_width
        QTest.mousePress(self.canvas, button, mods, start.toPoint())
        self.assertIsNotNone(self.canvas._fixed_cursor)
        QApplication.sendEvent(self.canvas, QMouseEvent(
            QEvent.Type.MouseMove, end, self.canvas.mapToGlobal(end), Qt.MouseButton.NoButton, button, mods))
        self.assertGreater(self.module.brush_width, before + 10)
        self.assertLess((self.canvas._fixed_cursor - start).manhattanLength(), 2)
        QTest.keyClick(self.canvas, Qt.Key.Key_Escape)
        self.assertEqual(self.module.brush_width, before)
        self.assertEqual(self.module.eraser_width, 28)
        self.assertIsNone(self.canvas._fixed_cursor)
        QTest.mouseRelease(self.canvas, button, mods, end.toPoint())
        self.assertEqual(len(self.module.layers[0].strokes), 1)

    def test_darwin_cocoa_control_option_drag_resizes_without_painting(self):
        self.module.set_view("material")
        self.module.set_tool("paint")
        start = self.canvas.widget_point((70, 66))
        end = start + QPointF(59, 0)
        right = Qt.MouseButton.RightButton
        keys = ALT | Qt.KeyboardModifier.MetaModifier
        before = self.module.brush_width
        layers = list(self.module.layers)
        view = (self.canvas.zoom, self.canvas.display_rect())
        with patch.object(sys, "platform", "darwin"):
            # Cocoa translates physical Control+left into RightButton.
            QTest.mousePress(self.canvas, right, keys, start.toPoint())
            self.assertIsNotNone(self.canvas._fixed_cursor)
            QApplication.sendEvent(self.canvas, QMouseEvent(
                QEvent.Type.MouseMove, end, self.canvas.mapToGlobal(end), Qt.MouseButton.NoButton, right, keys))
            self.assertGreater(self.module.brush_width, before + 10)
            self.assertLess((self.canvas._fixed_cursor - start).manhattanLength(), 2)
            QTest.keyRelease(self.canvas, Qt.Key.Key_Meta, ALT)
            self.assertEqual(self.module.brush_width, before)
            self.assertIsNone(self.canvas._fixed_cursor)
            QTest.mouseRelease(self.canvas, right, ALT, end.toPoint())
            self.assertEqual(self.module.layers, layers)
            self.assertEqual((self.canvas.zoom, self.canvas.display_rect()), view)

    def test_stale_initial_preview_cannot_replace_new_bottom_photo(self):
        first_started = Event()
        release_first = Event()
        replacement = self.write(self.inputs / "replacement.tif", self.base + 7000)
        initialize = composite_module._initialize_preview

        def delayed(identity, layers, blend, cancelled):
            if identity[0] == str(self.clean):
                first_started.set()
                release_first.wait(4)
            return initialize(identity, layers, blend, cancelled)

        with patch.object(self.module, "_requires_background_preview", return_value=True), patch.object(
                composite_module, "_initialize_preview", side_effect=delayed):
            self.module.set_base_paths(self.clean)
            self.assertTrue(first_started.wait(1))
            self.module.set_base_paths(replacement)
            release_first.set()
            self.module._initial_request[2].result(timeout=4)
            for _ in range(30):
                time.sleep(.01)
                QApplication.processEvents()
                if self.canvas.image_size != (0, 0):
                    break
            self.assertEqual(self.canvas.image_size, (530, 340))
            self.assertEqual(self.pixel(15, 15), (2300 + 7000) >> 8)
            self.assertEqual(self.module._preview_identity[0], str(replacement))

    def test_center_of_thin_zoomed_out_frame_moves_instead_of_scaling(self):
        self.module.set_view("material")
        self.module.set_tool("paint")
        self.module.width_slider.setValue(3)
        self.drag((31, 65), (129, 65))
        self.module.set_view("blend")
        self.module.set_tool("move")
        self.canvas.set_zoom(.28)
        self.drag((80, 65), (91, 79))
        layer = self.module.layers[0].primary
        self.assertEqual(layer.length_scale, 1)
        self.assertEqual(layer.width_scale, 1)
        self.assertGreater(layer.offset_x, 6)
        self.assertGreater(layer.offset_y, 10)

    def test_candidate_sensitivity_right_shows_more_and_accept_is_editable_and_undoable(self):
        path = str(self.first)
        self.module.proposals[path] = [
            Stroke([(.05, .2), (.25, .2)], 9, 3, auto_score=96),
            Stroke([(.6, .55), (.8, .55)], 9, 3, auto_score=44),
        ]
        self.module.set_view("material")
        self.module.candidate_section.header.setChecked(True)
        slider = self.module.threshold_slider
        self.assertTrue(slider.invertedAppearance())
        slider.setValue(slider.maximum())
        self.assertEqual(self.module.candidate_list.count(), 0)
        slider.setSingleStep(50)
        QTest.keyClick(slider, Qt.Key.Key_Right)
        self.assertEqual(self.module.candidate_list.count(), 1)
        QTest.keyClick(slider, Qt.Key.Key_Right)
        self.assertEqual(self.module.candidate_list.count(), 2)
        QTest.mouseClick(self.module.accept_button, LEFT)
        self.assertEqual(len(self.module.layers), 1)
        self.assertFalse(self.module.layers[0].locked)
        self.assertEqual(self.module.candidate_list.count(), 1)
        self.assertTrue(self.module.undo())
        self.assertEqual(self.module.candidate_list.count(), 2)

    def test_batch_detection_cancels_and_honors_visible_editable_threshold(self):
        self.module.set_sources([self.first, self.second])
        started, release = Event(), Event()

        def analyze(*_):
            started.set()
            release.wait(5)
            return [Stroke([(.05, .2), (.25, .2)], 9, 3, auto_score=88),
                    Stroke([(.6, .55), (.8, .55)], 9, 3, auto_score=71)]

        with patch.object(composite_module, "detect_source", new=analyze), patch.object(
                composite_module, "drop_fixed_position_candidate_strokes", return_value=0):
            QTest.mouseClick(self.module.detect_all, LEFT)
            self.assertTrue(started.wait(3))
            job = self.module._detect_job
            QTest.mouseClick(self.module.cancel_detection_button, LEFT)
            self.assertIsNone(self.module._detect_job)
            release.set()
            job.result(timeout=5)
            QTest.qWait(30)
            self.assertEqual(self.module.proposals, {})
            self.assertEqual(self.module.view, "blend")
            QTest.mouseClick(self.module.detect_all, LEFT)
            self.module._detect_job.result(timeout=5)
            for _ in range(100):
                if self.module._detect_job is None:
                    break
                QTest.qWait(20)
        self.assertEqual(self.module.view, "blend")
        self.assertEqual(self.module.candidate_list.count(), 2)
        QTest.mouseClick(self.module.accept_all, LEFT)
        self.assertEqual([layer.primary.auto_score for layer in self.module.layers], [88, 88])
        self.assertTrue(all(not layer.locked for layer in self.module.layers))
        self.module.batch_threshold_slider.setValue(71)
        QTest.mouseClick(self.module.accept_all, LEFT)
        self.assertEqual([layer.primary.auto_score for layer in self.module.layers], [88, 88, 71, 71])
        self.assertTrue(self.module.undo())
        self.assertEqual(len(self.module.layers), 2)

    def test_alignment_coordinates_and_keyboard_nudge_slider_and_canvas_reset(self):
        projected = self.write(self.inputs / "aligned.tif", self.base)
        self.module.import_alignment([{"path": str(self.first), "aligned_path": str(projected),
                                       "segments": [[30, 65, 135, 65], [301, 188, 420, 188]],
                                       "aligned_segments": [[45, 80, 150, 80], None]}], self.clean)
        valid, pending = self.module.layers
        self.assertEqual(self.module.originals[str(projected)], str(self.first))
        self.assertFalse(valid.locked or pending.locked)
        self.assertTrue(pending.alignment_pending)
        self.assertEqual(valid.primary.points[0], (45 / 529, 80 / 339))
        self.assertEqual(pending.primary.points[0], (301 / 529, 188 / 339))
        QTest.mouseClick(self.module.source_toggle, LEFT)
        self.assertTrue(np.allclose(self.module.layers[0].primary.points[0], (30 / 529, 65 / 339)))
        self.assertEqual(self.module.layers[1], pending)
        QTest.keyClick(self.canvas, Qt.Key.Key_Right)
        QTest.keyClick(self.canvas, Qt.Key.Key_Up, SHIFT)
        self.assertEqual(self.module.layers[0].primary.offset_x, 1)
        self.assertEqual(self.module.layers[0].primary.offset_y, -10)
        self.assertEqual(self.module.layers[1].primary.offset_x, 0)
        slider = self.module.fields["brightness_override"][0]
        slider.setValue(150)
        QTest.mouseDClick(slider.readout, LEFT)
        self.assertEqual(self.module.layers[0].primary.brightness_override, 100)
        self.assertEqual(slider.readout.text(), "100%")
        self.canvas.fit()
        click = self.canvas.widget_point((100, 105)).toPoint()
        QTest.mouseDClick(self.canvas, LEFT, pos=click)
        center = self.canvas.image_point(self.canvas.viewport_rect().center())
        self.assertAlmostEqual(self.canvas.zoom * self.canvas.devicePixelRatioF(), 1)
        self.assertAlmostEqual(center.x(), 100, delta=1)
        self.assertAlmostEqual(center.y(), 105, delta=1)
        QTest.mouseDClick(self.canvas, LEFT, pos=self.canvas.viewport_rect().center().toPoint())
        self.assertTrue(self.canvas._fit)


if __name__ == "__main__":
    unittest.main()
