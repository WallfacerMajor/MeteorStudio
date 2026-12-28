"""Targeted geometry and time regressions for optional moving-light review."""
from __future__ import annotations

import unittest

from video_interference import classify_moving_interference
from video_meteor_core import VideoEvent


def candidate(frame, line, width, height, score=55, category='meteor'):
    event = VideoEvent(frame=frame, score=score,
                       lines=[[line[0] / width, line[1] / height,
                               line[2] / width, line[3] / height]], accepted=category == 'meteor')
    event.category, event.reason, event.last_frame = category, '', frame + 1
    return event


class MovingInterferenceTest(unittest.TestCase):
    def test_interrupted_single_light_and_stationary_sweeping_glare(self):
        width, height = 1280, 720
        lights = [candidate(second * 25, (200 + second * 11, 240,
                                           209 + second * 11, 243), width, height)
                  for second in (0, 1, 3, 4, 6)]
        fast = candidate(3 * 25 + 4, (232, 205, 235, 263), width, height, 96)
        result = classify_moving_interference(lights + [fast], 25, width, height)
        self.assertTrue(all(item.category == 'ground' for item in result[:-1]))
        self.assertEqual(result[-1].category, 'meteor')
        glare = []
        for second in range(7):
            for offset, delta in ((0, (9, 2)), (19, (2, 10)), (37, (8, 8))):
                glare.append(candidate(second * 25, (600 + offset, 570,
                                                        600 + offset + delta[0], 570 + delta[1]),
                                       width, height))
        reviewed = classify_moving_interference(glare, 25, width, height)
        self.assertTrue(all(item.category == 'ground' for item in reviewed))

    def test_moving_light_clusters_and_simultaneous_real_trails(self):
        for width, height, start_x, y, direction in ((640, 360, 100, 40, 1),
                                                      (1920, 1080, 1500, 850, -1)):
            with self.subTest(width=width, direction=direction):
                events = []
                lights = []
                for second in range(6):
                    x = start_x + direction * second * width * .022
                    for index, offset in enumerate((0, width * .035, width * .07)):
                        dx, dy = ((9, 3), (3, 10), (7, 7))[index]
                        item = candidate(second * 25 + 2, (x + offset, y, x + offset + dx, y + dy),
                                         width, height)
                        events.append(item)
                        lights.append(item)
                down = candidate(3 * 25 + 3, (start_x + direction * 3 * width * .022 + 5, y - 45,
                                               start_x + direction * 3 * width * .022 + 10, y + 12),
                                 width, height, 92)
                horizontal = candidate(4 * 25 + 4, (start_x + direction * 4 * width * .022,
                                                     y + 10, start_x + direction * 4 * width * .022 + 70,
                                                     y + 10), width, height, 90)
                events.extend((down, horizontal))
                result = classify_moving_interference(events, 25, width, height)
                self.assertEqual(sum(item.category == 'ground' for item in result), len(lights))
                self.assertEqual([item.category for item in result[-2:]], ['meteor', 'meteor'])
                self.assertTrue(all(item.accepted for item in result[-2:]))
                self.assertTrue(all(item.category == 'meteor' for item in events), 'input remains unchanged')

    def test_stationary_or_short_group_and_isolated_weak_trail(self):
        width, height = 960, 540
        events = []
        for second in range(6):
            for offset in (0, 25):
                events.append(candidate(second * 25, (300 + offset, 120, 310 + offset, 123), width, height))
        one_off = candidate(3 * 25, (570, 420, 580, 414), width, height, 52, 'suspected')
        events.append(one_off)
        result = classify_moving_interference(events, 25, width, height)
        self.assertTrue(all(item.category == 'meteor' for item in result[:-1]))
        self.assertEqual(result[-1].category, 'suspected')
        short = classify_moving_interference(events[:6], 25, width, height)
        self.assertTrue(all(item.category == 'meteor' for item in short))


if __name__ == '__main__':
    unittest.main()
