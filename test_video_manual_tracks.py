"""Focused source geometry and native drag regression for manual meteor tracks."""
import json
import unittest

import numpy as np

import studio_qt
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.live_video_review import review_groups
from studio_qt.widgets.photo_canvas import PhotoCanvas
from studio_qt.widgets.video_manual_track import ManualTrackGesture
from video_ground_mask import filter_confirmed_ground
from video_live_same_screen import list_selected_tracks
from video_manual_tracks import set_manual_track


class VideoManualTrackTest(unittest.TestCase):
    def test_legacy_span_can_be_located_and_second_same_time_track_remains_independent(self):
        first = (.15, .2, .64, .3)
        second = (.16, .27, .62, .37)
        project = {"manual_ranges": [[22, 29], [35, 41]], "candidates": []}
        spatial, left = set_manual_track(project, 22, 29, first, frame_count=60, replace_range=True)
        self.assertEqual((left, project["candidates"], spatial["manual_ranges"]), (0, [], [[35, 41]]))
        both, right = set_manual_track(spatial, 22, 29, second, frame_count=60)
        self.assertEqual(right, 1)
        same, existing = set_manual_track(both, 22, 29, (*second[2:], *second[:2]), frame_count=60)
        self.assertIs(same, both)
        self.assertEqual(existing, right)
        revised, _ = set_manual_track(both, 22, 29, (.12, .25, .58, .34), frame_count=60,
                                      candidate_index=right)
        self.assertEqual(revised["candidates"][0], both["candidates"][0])
        self.assertNotEqual(revised["candidates"][1]["lines"], both["candidates"][1]["lines"])
        reopened = json.loads(json.dumps(revised))
        tracks = list_selected_tracks(reopened)
        self.assertEqual([(item["index"], item["start"], item["end"]) for item in tracks],
                         [(0, 22, 29), (1, 22, 29), (-1, 35, 41)])
        self.assertEqual([item["overlay_eligible"] for item in tracks], [True, True, False])
        self.assertTrue(all(row["manual_track"] for row in reopened["candidates"]))
        from video_ground_mask import encode_mask

        full = encode_mask(np.full((96, 160), 255, np.uint8))
        self.assertEqual(filter_confirmed_ground(reopened["candidates"], full, 160, 96, 50),
                         reopened["candidates"])

    def test_existing_exclusion_stays_excluded_when_its_location_is_edited(self):
        row = {"frame": 5, "last_frame": 12, "accepted": False, "decision": "exclude", "lines": []}
        project, index = set_manual_track({"candidates": [row]}, 5, 13, (.2, .4, .6, .3),
                                          frame_count=30, candidate_index=0)
        self.assertEqual(index, 0)
        self.assertEqual(project["candidates"][0]["decision"], "exclude")
        self.assertFalse(list_selected_tracks(project))

    def test_legacy_mixed_group_retains_excluded_review_row_but_not_other_excluded_rows(self):
        kept = {"frame": 16001, "last_frame": 16004, "accepted": True, "decision": "auto", "score": 63}
        excluded = {"frame": 15989, "last_frame": 16207, "accepted": False, "score": 95,
                    "decision": "exclude", "excluded_restore": {"accepted": True, "decision": "auto"}}
        rows = [excluded, kept, {**excluded, "frame": 16208, "last_frame": 16216}]
        groups = review_groups({"scan": {"candidates": rows}, "merge_nearby": True, "merge_gap": 1.}, 25., 2)
        self.assertEqual([(group["members"], group["accepted"], group["excluded"]) for group in groups],
                         [((0, 1), 1, 1)])
        self.assertEqual(rows[0]["decision"], "exclude")

    def test_drag_uses_native_video_coordinates_and_does_not_click_or_continue_after_escape(self):
        app = QApplication.instance() or QApplication([])
        canvas = PhotoCanvas()
        canvas.resize(640, 410)
        canvas.set_image(np.zeros((90, 160, 3), np.uint8))
        canvas.show()
        app.processEvents()
        self.addCleanup(canvas.close)
        line_tool = ManualTrackGesture(canvas)
        result, clicks, cancels = [], [], []
        line_tool.committed.connect(result.append)
        canvas.canvasClicked.connect(clicks.append)
        line_tool.cancelled.connect(lambda: cancels.append(True))
        self.assertTrue(line_tool.start())
        start = canvas.widget_point((28, 15)).toPoint()
        end = canvas.widget_point((110, 68)).toPoint()
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(canvas, end)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
        np.testing.assert_allclose(result, [[28 / 159, 15 / 89, 110 / 159, 68 / 89]], atol=.004)
        self.assertFalse(line_tool.active)
        self.assertFalse(clicks)

        canvas.center_on((75, 42), zoom=5)
        self.assertTrue(line_tool.start(result[0]))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=canvas.widget_point((67, 34)).toPoint())
        QTest.mouseMove(canvas, canvas.widget_point((113, 55)).toPoint())
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
        self.assertEqual(cancels, [True])
        self.assertEqual(len(result), 1)
        self.assertFalse(clicks)
