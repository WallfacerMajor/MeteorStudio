"""Focused R21 one-pass measurements and legacy project compatibility."""
from __future__ import annotations

import unittest

from video_meteor_core import VideoEvent, VideoInfo
from video_metrics import infer_event_metrics, lower_duplicate_review_priority
from video_scan import _merge_adjacent


class VideoMetricsTest(unittest.TestCase):
    def test_legacy_dict_keeps_effect_brightness_and_has_no_fabricated_priority(self):
        saved = {'frame': 25, 'last_frame': 29, 'score': 70,
                 'lines': [[.1, .2, .2, .2]], 'brightness': 1.7,
                 'category': 'meteor', 'reason': 'saved candidate'}
        info = {'width': 1000, 'height': 500, 'fps': 25}
        self.assertIs(infer_event_metrics(saved, info), saved)
        self.assertEqual(saved['duration_s'], .2)
        self.assertAlmostEqual(saved['length_px'], 99.9, places=1)
        self.assertIsNone(saved['detected_brightness'])
        self.assertIsNone(saved['review_priority'])
        self.assertEqual(saved['review_reason'], 'saved candidate')
        self.assertEqual(saved['brightness'], 1.7)

    def test_merged_meteor_uses_full_axis_span_and_peak_signal(self):
        first = VideoEvent(frame=0, score=80,
                           lines=[[.1, .2, .2, .2]], accepted=True, brightness=1.4)
        second = VideoEvent(frame=25, score=70,
                            lines=[[.2, .2, .32, .2]], accepted=True)
        for event, last, signal in ((first, 20, 30.), (second, 45, 50.)):
            event.category, event.reason = 'meteor', 'short trail'
            event.last_frame = last
            event.thumbnail_frame = event.frame
            event.detected_brightness = signal
            event.axis_direction = .98
            event.axis_support = .9
            event.axis_strength = 25.
            event.ridge_ratio = 2.5
        result = _merge_adjacent([first, second], 25, 1000, 500)
        self.assertEqual(result, [first])
        infer_event_metrics(first, VideoInfo(1000, 500, 25, 75, 3.), scanned=True)
        self.assertEqual(first.duration_s, 1.84)
        self.assertAlmostEqual(first.length_px, 219.78, places=1)
        self.assertEqual(first.detected_brightness, 50.)
        self.assertEqual(first.brightness, 1.4)
        self.assertIsInstance(first.review_priority, float)
        self.assertTrue(first.review_reason)

    def test_coherent_faint_streak_can_rank_before_bright_ground_light(self):
        info = VideoInfo(1000, 500, 25, 75, 3.)
        weak = VideoEvent(frame=25, score=53, lines=[[.2, .3, .28, .35]])
        weak.category, weak.reason = 'suspected', 'faint trail'
        weak.last_frame = 29
        weak.detected_brightness = 15.
        weak.axis_direction, weak.axis_support = .99, .9
        weak.axis_strength, weak.ridge_ratio = 9., 1.3
        lamp = VideoEvent(frame=25, score=100, lines=[[.1, .8, .5, .8]])
        lamp.category, lamp.reason = 'ground', 'repeated lamp'
        lamp.last_frame = 50
        lamp.detected_brightness = 220.
        lamp.axis_direction, lamp.axis_support = .2, .9
        lamp.axis_strength, lamp.ridge_ratio = 40., 3.5
        infer_event_metrics(weak, info, scanned=True)
        infer_event_metrics(lamp, info, scanned=True)
        self.assertGreater(weak.review_priority, lamp.review_priority)
        self.assertEqual(weak.category, 'suspected')
        self.assertEqual(lamp.category, 'ground')

    def test_only_weaker_same_track_fragment_moves_down_in_review_order(self):
        info = VideoInfo(960, 540, 25, 250, 10.)
        lines = (
            [100/960, 100/540, 160/960, 100/540],
            [145/960, 100/540, 200/960, 100/540],
            [400/960, 210/540, 460/960, 210/540],
            [140/960, 80/540, 140/960, 140/540],
        )
        events = []
        for frame, score, line in ((100, 80, lines[0]), (105, 55, lines[1]),
                                   (100, 70, lines[2]), (100, 60, lines[3])):
            event = VideoEvent(frame=frame, score=score, lines=[line], accepted=True)
            event.category, event.reason = 'meteor', 'short trail'
            event.last_frame = frame+3
            event.detected_brightness = 30.
            event.axis_direction, event.axis_support = .97, .9
            event.axis_strength, event.ridge_ratio = 25., 2.5
            infer_event_metrics(event, info, scanned=True)
            events.append(event)
        prior = [(event.review_priority, event.category, event.accepted,
                  event.duration_s, event.length_px) for event in events]
        lower_duplicate_review_priority(events, info)
        self.assertEqual(events[0].review_priority, prior[0][0])
        self.assertLess(events[1].review_priority, prior[1][0])
        self.assertIn('同一轨迹', events[1].review_reason)
        self.assertEqual(events[2].review_priority, prior[2][0])
        self.assertEqual(events[3].review_priority, prior[3][0])
        self.assertEqual([(event.category, event.accepted, event.duration_s,
                           event.length_px) for event in events],
                         [(row[1], row[2], row[3], row[4]) for row in prior])


if __name__ == '__main__':
    unittest.main()
