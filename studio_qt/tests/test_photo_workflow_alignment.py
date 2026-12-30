"""Verify the handoff from the photo workflow's alignment into compositing."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton

from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class PhotoWorkflowAlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="photo-workflow-alignment-", ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        isolate_environment(self.root / "profile")
        self.app = QApplication.instance() or QApplication([])
        self.window = MainWindow(autosave_path=self.root / "test-autosave.meteorqt", restore_autosave=False)
        self.window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.window.resize(1050, 670)
        self.window.show()
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(self.window.hide)
        self.addCleanup(self.window.shutdown_project)
        self.window._create_photo_workflow()

    def write(self, name):
        path = self.root / name
        tifffile.imwrite(path, np.full((96, 144, 3), 2250, np.uint16), photometric="rgb")
        return path

    def base(self, kind):
        base = {"kind": kind, "developed_path": str(self.write("developed.tif")),
                "width": 144, "height": 96, "developed_direct": False, "source_path": ""}
        self.window.photo_workflow["base_kind"] = kind
        self.window.accept_photo_workflow_base(base)
        return base

    def items(self):
        return [{"path": str(self.write(name)), "width": 144, "height": 96, "tracks": [[31, 22, 82, 61]]}
                for name in ("meteor-good.tif", "meteor-review.tif", "meteor-miss.tif")]

    def test_completed_alignment_keeps_review_hidden_and_original_editable(self):
        base = self.base("single")
        items = self.items()
        self.window.import_workflow_screening(items, base)
        self.assertEqual(self.window.current_module, "alignment")
        alignment = self.window.alignment
        self.assertEqual(alignment.reference, base["developed_path"])
        self.assertTrue(alignment.reference_focal.isVisible())
        alignment.reference_focal.setValue(24)
        projected = [dict(track_index=0, aligned_start_normalized=[.30, .31], aligned_end_normalized=[.70, .61])]
        manifest = {"base_layer": base["developed_path"], "base_size": [144, 96], "items": [
            {"source": items[0]["path"], "output_layer": str(self.write("projected-good.tif")), "status": "已导出",
             "output_size": [144, 96], "aligned_tracks": projected},
            {"source": items[1]["path"], "output_layer": str(self.write("projected-review.tif")),
             "status": "已导出（需复查）", "output_size": [144, 96], "aligned_tracks": projected},
            {"source": items[2]["path"], "output_layer": items[2]["path"], "status": "已输出（原始状态）"},
        ]}

        def perform(snapshot, directory, *_args, **_kwargs):
            self.assertEqual(snapshot["reference"], base["developed_path"])
            self.assertFalse(snapshot["laboratory"])
            self.assertFalse(snapshot["local_projection"])
            (directory / "alignment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with patch.object(alignment, "_software", return_value=(None, None)), patch.object(alignment, "export", perform):
            QTest.mouseClick(alignment.align_button, Qt.MouseButton.LeftButton)
            wait_for(lambda: self.window.current_module == "composite", "alignment automatically continues")
        workspace = self.window.composite
        self.assertEqual(workspace.base_paths, [base["developed_path"]])
        self.assertFalse(workspace.workflow_align_button.isVisible())
        self.assertEqual([layer.alignment_pending for layer in workspace.layers], [False, True, True])
        self.assertEqual([layer.visible for layer in workspace.layers], [True, False, False])
        self.assertEqual(workspace.export_snapshot()["count"], 1)
        pending = workspace.layer_list.itemWidget(workspace.layer_list.item(2))
        QTest.mouseClick(pending.findChild(QToolButton, "compositeLayer_visible"), Qt.MouseButton.LeftButton)
        self.assertEqual(workspace.layers[2].primary.source_mode, "original")
        self.assertEqual(workspace.export_snapshot()["count"], 2)
        wait_for(lambda: workspace.canvas.image_size == (144, 96), "decoded blend canvas")
        pending = workspace.layer_list.itemWidget(workspace.layer_list.item(2))
        QTest.mouseClick(pending.findChild(QPushButton, "compositeLocate"), Qt.MouseButton.LeftButton)
        self.assertEqual(workspace._selected, {workspace.layers[2].id})
        workspace.set_tool("move")
        start = workspace.canvas.widget_point((55, 40)).toPoint()
        finish = workspace.canvas.widget_point((65, 49)).toPoint()
        QTest.mousePress(workspace.canvas, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(workspace.canvas, finish)
        QTest.mouseRelease(workspace.canvas, Qt.MouseButton.LeftButton, pos=finish)
        self.assertGreater(workspace.layers[2].primary.offset_x, 5)

    def test_panorama_keeps_unplaced_tracks_and_preserves_association(self):
        base = self.base("panorama")
        pts = self.root / "source-panorama.pts"
        pts.write_text("# fixture", encoding="utf-8")
        base["pts_path"] = str(pts)
        items = self.items()
        self.window.import_workflow_screening(items, base)
        self.assertEqual(self.window.current_module, "composite")
        workspace = self.window.composite
        self.assertEqual((workspace.mode, workspace.base_paths), ("panorama", [base["developed_path"]]))
        self.assertEqual(workspace.panorama_pts, str(pts))
        self.assertTrue(workspace.workflow_align_button.isVisible())
        self.assertTrue(workspace.workflow_align_button.isEnabled())
        self.assertFalse(workspace.auto_panorama_button.isVisible())
        self.assertEqual(len(workspace.layers), 3)
        self.assertEqual(workspace.export_snapshot()["count"], 0)
        saved = self.root / "test.meteorqt"
        self.assertTrue(self.window.save_project(saved))
        self.assertTrue(self.window.load_project(saved))
        workspace = self.window.composite
        self.assertEqual((workspace.mode, workspace.base_paths), ("panorama", [base["developed_path"]]))
        self.assertEqual(workspace.panorama_pts, str(pts))
        self.assertEqual(len(workspace.layers), 3)

    def test_panorama_starts_without_pts_and_keeps_anchor_fallback(self):
        base = self.base("panorama")
        self.window.import_workflow_screening(self.items()[:1], base)
        workspace = self.window.composite
        QTest.mouseClick(workspace.workflow_align_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: bool(workspace.panorama_automatic), "panorama solver returned")
        result, = workspace.panorama_automatic.values()
        self.assertEqual(result["geometry_status"], "review")
        self.assertEqual(workspace.export_snapshot()["count"], 0)
        self.assertTrue(workspace.start_anchors_button.isEnabled())
        QTest.mouseClick(workspace.start_anchors_button, Qt.MouseButton.LeftButton)
        self.assertEqual(workspace.tool, "anchor")


if __name__ == "__main__":
    unittest.main()
