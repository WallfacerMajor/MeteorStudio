"""Non-meteor curve editor interactions using native Qt widget events."""
import os
import unittest

import studio_qt  # Preload Windows ICU before importing PySide6 in Conda.

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.tests.acceptance_driver import click, drag
from studio_qt.widgets.video_speed_curve import VideoSpeedCurve, _point
from video_intervals import SPEED_CURVE_PRESETS, normalize_speed_curve


class VideoSpeedCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.editor = VideoSpeedCurve()
        self.editor.resize(330, 130)
        self.editor.set_curve(SPEED_CURVE_PRESETS["smooth_fast"], 3.5)
        self.values = []
        self.editor.pointsChanged.connect(self.values.append)
        self.addCleanup(self.editor.close)
        QTest.qWait(40)

    def test_preset_popup_displays_minicurves_and_commits_once(self):
        combo = self.editor.preset
        self.assertEqual(combo.count(), len(SPEED_CURVE_PRESETS) + 1)
        self.assertTrue(all(not combo.itemIcon(index).isNull() for index in range(1, combo.count())))
        click(combo)
        QTest.keyClick(combo.view(), Qt.Key.Key_End)
        QTest.keyClick(combo.view(), Qt.Key.Key_Return)
        QTest.qWait(35)
        self.assertEqual(combo.currentText(), "前快后慢 40×")
        self.assertEqual(self.values, [SPEED_CURVE_PRESETS["fast_slow_40"]])

    def test_real_drag_only_applies_on_release_and_keeps_sorted_points(self):
        graph = self.editor.graph
        original = graph.points
        index = 3
        bounds = graph._bounds()
        start = _point(bounds, original[index]).toPoint()
        target = start + QPoint(18, -12)
        QTest.mousePress(graph, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(graph, target, 20)
        self.assertNotEqual(graph.points, original)
        self.assertEqual(self.values, [])
        QTest.mouseRelease(graph, Qt.MouseButton.LeftButton, pos=target)
        self.assertEqual(len(self.values), 1)
        self.assertEqual(normalize_speed_curve(self.values[0]), self.values[0])
        self.assertGreater(self.values[0][index][1], original[index][1])
        self.assertEqual(self.values[0][:index], original[:index])
        self.assertEqual(self.values[0][index + 1:], original[index + 1:])

    def test_escape_reverts_draft_and_endpoint_time_stays_fixed(self):
        graph = self.editor.graph
        original = graph.points
        start = _point(graph._bounds(), original[0]).toPoint()
        target = start + QPoint(38, -16)
        QTest.mousePress(graph, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(graph, target, 20)
        QTest.keyClick(graph, Qt.Key.Key_Escape)
        QTest.mouseRelease(graph, Qt.MouseButton.LeftButton, pos=target)
        self.assertEqual(graph.points, original)
        self.assertEqual(self.values, [])
        drag(graph, start, target)
        self.assertEqual(len(self.values), 1)
        self.assertEqual(self.values[0][0][0], 0.)
        self.assertGreater(self.values[0][0][1], 1.)
        self.assertEqual(self.values[0][-1][0], 1.)

    def test_reset_signal_and_empty_selection(self):
        reset = []
        self.editor.resetRequested.connect(lambda: reset.append(True))
        click(self.editor.reset)
        self.assertEqual(reset, [True])
        self.assertEqual(self.values, [])
        self.editor.clear_curve()
        self.assertTrue(self.editor.isHidden())
        self.assertEqual(self.editor.graph.points, ())
