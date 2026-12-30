"""Qt pointer interactions for video time rulers, without loading an application project."""
from __future__ import annotations

import unittest

import studio_qt
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolTip

from studio_qt.widgets.video_live_timeline import LiveSourceTimeline
from studio_qt.widgets.video_velocity_timeline import TIMELINE_COLORS, TimelineSegment, VelocityTimeline
from video_intervals import VideoInterval, source_positions


def _point(widget, frame, y=34):
    return QPoint(widget._x(frame), y)


def _drag(widget, start, end, modifiers=Qt.KeyboardModifier.NoModifier):
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, modifiers, start)
    QTest.mouseMove(widget, end)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, modifiers, end)


class VelocityTimelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _show(self, widget):
        self.addCleanup(widget.close)
        self.addCleanup(QToolTip.hideText)
        widget.resize(900, 71)
        widget.show()
        self.app.processEvents()
        return widget

    def test_editing_while_using_retimed_display_frames_and_compact_height(self):
        widget = VelocityTimeline()
        widget.setRange(0, 249)
        widget.fps = 25.
        widget.set_segments([TimelineSegment(0, 100, 2., "nonmeteor", 0, 200, 100),
                             TimelineSegment(100, 125, 1., "buffer", 200, 225, 25, (True, False)),
                             TimelineSegment(125, 155, .5, "meteor", 225, 240, 30, True),
                             TimelineSegment(155, 250, 1., "buffer", 240, 335, 95)],
                            mode="retime", selected=2)
        positions = source_positions([VideoInterval(0, 200, "nonmeteor", 2.),
                                      VideoInterval(200, 225, "buffer", 1.),
                                      VideoInterval(225, 240, "meteor", .5),
                                      VideoInterval(240, 335, "buffer", 1.)], 335, 25., 0.)
        widget.set_source_mapper(lambda frame: positions[frame])
        widget.set_activity(((226, 30), (232, 55), (236, 70)), mapper=positions.searchsorted)
        self._show(widget)
        self.assertEqual(len(widget._activity_columns()), 3)

        chosen, speed, bounds, added = [], [], [], []
        widget.segment_selected.connect(chosen.append)
        widget.segment_speed_requested.connect(lambda index, _: speed.append(index))
        widget.segment_bounds_changed.connect(lambda *values: bounds.append(values))
        widget.segment_added.connect(lambda *values: added.append(values))
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 140))
        self.assertEqual((chosen, widget.value()), ([2], 140))
        QTest.mouseClick(widget, Qt.MouseButton.RightButton, pos=_point(widget, 115))
        self.assertEqual(speed, [1])
        _drag(widget, _point(widget, 125), _point(widget, 128))
        self.assertEqual(bounds, [(2, 226, 240)])

        widget.set_compact_height(42)
        self.app.processEvents()
        _drag(widget, _point(widget, 12), _point(widget, 30), Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(added, [(24, 60)])
        self.assertEqual(widget.height(), 42)
        widget.zoom_by(.5, widget._x(125))
        self.assertEqual(widget.view_span, 125.)
        self.assertAlmostEqual(widget._frame(widget._x(125)), 125., delta=.2)
        self.assertFalse(widget.grab().isNull())

    def test_same_screen_limits_and_play_position_are_local(self):
        retime = self._show(VelocityTimeline())
        retime.setValue(35)
        same = LiveSourceTimeline()
        same.set_plan(fps=25, frames=800, base=(300, 322), bounds=(270, 380),
                      required_end=350, mode="source")
        self._show(same)
        changes = []
        same.boundsChanged.connect(changes.append)
        _drag(same, _point(same, 380, 25), _point(same, 340, 25))
        self.assertEqual(changes, [(270, 350)])
        QTest.mouseClick(same, Qt.MouseButton.LeftButton, pos=_point(same, 320))
        self.assertEqual((same.value(), retime.value()), (320, 35))
        same.clear_plan()
        QTest.mouseClick(same, Qt.MouseButton.LeftButton, pos=_point(same, 308))
        self.assertEqual(same.value(), 308)
        self.assertFalse(same.grab().isNull())

    def test_playhead_and_ruler_scrub_during_drag_in_all_display_modes(self):
        for mode in ("source", "retime", "compare"):
            with self.subTest(mode=mode):
                if mode == "compare":
                    widget = LiveSourceTimeline()
                    widget.set_plan(fps=25, frames=360, base=(70, 100), bounds=(45, 240),
                                    required_end=200)
                else:
                    widget = VelocityTimeline()
                    widget.setRange(0, 359)
                    widget.set_segments([TimelineSegment(0, 45, 2., "nonmeteor", 0, 45, 45),
                                         TimelineSegment(45, 140, 1., "meteor", 45, 140, 95, True),
                                         TimelineSegment(140, 360, 1., "buffer", 140, 360, 220, True)],
                                        mode=mode, selected=1)
                self._show(widget)
                widget.setValue(45)
                widget.marks = [(45, 45, "#8edccb", 7, False)]
                values, starts, releases, edits, clicks, marks = [], [], [], [], [], []
                widget.valueChanged.connect(values.append)
                widget.seekStarted.connect(lambda: starts.append(True))
                widget.sliderReleased.connect(lambda: releases.append(True))
                widget.segment_bounds_changed.connect(lambda *args: edits.append(args))
                widget.segment_selected.connect(clicks.append)
                widget.candidateClicked.connect(marks.append)
                if mode == "compare":
                    widget.boundsChanged.connect(edits.append)

                # The head cap overlaps a range/segment handle and a candidate
                # mark at frame 45. The cap owns the gesture.
                QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 45, 16))
                QTest.mouseMove(widget, _point(widget, 85, 16))
                self.assertEqual(widget.value(), 85)
                self.assertTrue(widget.isSliderDown())
                self.assertEqual(releases, [])
                QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 114, 16))
                self.assertEqual((widget.value(), len(starts), len(releases)), (114, 1, 1))
                self.assertFalse(widget.isSliderDown())

                # Grab the vertical stroke and scrub while the timeline is zoomed.
                widget.zoom_by(.5, widget._x(114))
                viewport_start = widget.view_start
                QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 114, 44))
                QTest.mouseMove(widget, _point(widget, 130, 44))
                self.assertEqual(widget.value(), 130)
                QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 130, 44))
                self.assertEqual(widget.view_start, viewport_start)
                QTest.mouseMove(widget, _point(widget, 142, 44))
                self.assertEqual(widget.value(), 130)

                QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 150, 8))
                self.assertEqual(widget.value(), 150)
                QTest.mouseMove(widget, _point(widget, 167, 8))
                self.assertEqual(widget.value(), 167)
                QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 167, 8))
                self.assertEqual((edits, clicks, marks), ([], [], []))
                self.assertEqual((len(starts), len(releases)), (3, 3))
                self.assertEqual(values[-1], 167)

    def test_narrow_blocks_can_be_clicked_and_panning_still_works(self):
        widget = self._show(VelocityTimeline())
        widget.setRange(0, 3599)
        widget.set_segments([TimelineSegment(0, 1000, 8., "nonmeteor", 0, 1000, 125),
                             TimelineSegment(1000, 1015, 1., "meteor", 1000, 1015, 15, True),
                             TimelineSegment(1015, 1030, 1., "buffer", 1015, 1030, 15, True),
                             TimelineSegment(1030, 3600, 8., "nonmeteor", 1030, 3600, 321)],
                            mode="retime")
        selected, changed, candidates = [], [], []
        widget.segment_selected.connect(selected.append)
        widget.segment_bounds_changed.connect(lambda *args: changed.append(args))
        widget.candidateClicked.connect(candidates.append)
        for frame in (1007, 1022):
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=_point(widget, frame))
        self.assertEqual(selected, [1, 2])
        self.assertFalse(changed)

        widget.zoom_by(.5, widget._x(1200))
        widget.marks = [(1160, 1162, "#8edccb", 11, False)]
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=_point(widget, 1160, 21))
        self.assertEqual(candidates, [11])
        for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            position = QPoint(widget.width() // 2 + 60, 45)
            target = position + QPoint(29, 0)
            value, viewport_start = widget.value(), widget.view_start
            QTest.mousePress(widget, button, pos=position)
            QTest.mouseMove(widget, target)
            QTest.mouseRelease(widget, button, pos=target)
            self.assertLess(widget.view_start, viewport_start)
            self.assertEqual(widget.value(), value)
        self.assertEqual(selected, [1, 2])
        self.assertFalse(changed)

    def test_source_and_preview_share_hues_and_full_video_scale_prioritizes_meteors(self):
        from PySide6.QtGui import QColor

        def sample(widget, frame, y):
            pixmap = widget.grab()
            scale = pixmap.devicePixelRatio()
            return pixmap.toImage().pixelColor(round(widget._x(frame) * scale), round(y * scale)).name()

        segments = [TimelineSegment(start, end, 1., kind, start, end, end - start)
                    for start, end, kind in ((0, 55, "nonmeteor"), (55, 75, "buffer"), (75, 110, "meteor"),
                                              (110, 135, "buffer"), (135, 300, "nonmeteor"))]
        same = self._show(LiveSourceTimeline())
        for mode in ("source", "compare"):
            same.set_plan(fps=25., frames=300, base=(75, 110), bounds=(40, 140), required_end=110,
                          mode=mode, context_segments=segments)
            self.assertEqual(sample(same, 90, same._track_top + 12), TIMELINE_COLORS["meteor"][0])
            warm = QColor(sample(same, 63, same._track_top + 12))
            self.assertGreater(warm.red() - warm.blue(), 45)

        widget = self._show(VelocityTimeline())
        widget.setRange(0, 299)
        for mode in ("source", "retime"):
            widget.set_segments(segments, mode=mode)
            self.assertEqual(sample(widget, 90, widget._track_top + 22), TIMELINE_COLORS["meteor"][0])
        far = [TimelineSegment(start, end, 1., kind, start, end, end - start)
               for start, end, kind in ((0, 60000, "nonmeteor"), (60000, 60004, "buffer"),
                                         (60004, 60010, "meteor"), (60010, 60015, "buffer"),
                                         (60015, 137316, "nonmeteor"))]
        widget.setRange(0, 137315)
        widget.set_segments(far, mode="source")
        widget.set_activity([(60007, 500.)])
        far_color = QColor(sample(widget, 60007, widget._track_top + 6))
        self.assertGreater(far_color.green() - far_color.red(), 55)


if __name__ == "__main__":
    unittest.main()
