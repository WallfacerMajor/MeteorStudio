"""Focused parity, pacing, and cancellation checks for interval preview."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_intervals import VideoInterval, source_positions
from video_meteor_core import probe_video
from video_preview_playback import PreviewPlayback


def make_video(path, count=16):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25,
                             (160, 90))
    for frame in range(count):
        writer.write(np.full((90, 160, 3), min(frame * 12, 250), np.uint8))
    writer.release()


def collect(player, generation, limit=5):
    frames, statuses = [], []
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        for kind, payload, event_generation in player.poll():
            if event_generation != generation:
                raise AssertionError('stale generation leaked through poll')
            if kind == 'frame':
                frames.append(payload)
            else:
                statuses.append(payload)
        if statuses and statuses[-1]['state'] in ('ended', 'error'):
            break
        time.sleep(.005)
    return frames, statuses


class PreviewPlaybackTests(unittest.TestCase):
    def test_bounded_source_stops_after_exclusive_last_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video, 24)
            info = probe_video(video)
            intervals = [VideoInterval(0, 24, 'nonmeteor', 8)]
            player = PreviewPlayback(video, info)
            try:
                generation = player.play('source', 5, intervals, 1,
                                         stop_source_frame=10)
                frames, statuses = collect(player, generation)
                self.assertEqual([item['source_frame'] for item in frames],
                                 [5, 6, 7, 8, 9])
                self.assertEqual(statuses[-1]['state'], 'ended')
                self.assertEqual(player.current_source_frame, 9)
                with self.assertRaises(ValueError):
                    player.play('source', 10, intervals, 1,
                                stop_source_frame=10)
                continuous = player.play('source', 20, intervals, 1)
                tail, tail_status = collect(player, continuous)
                self.assertEqual([item['source_frame'] for item in tail],
                                 [20, 21, 22, 23])
                self.assertEqual(tail_status[-1]['state'], 'ended')
            finally:
                player.close()

    def test_bounded_rendered_meteor_delivers_last_repeated_frame_under_slow_poll(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video, 30)
            info = probe_video(video)
            intervals = [VideoInterval(0, 10, 'nonmeteor', 8),
                         VideoInterval(10, 14, 'meteor', .25),
                         VideoInterval(14, 30, 'nonmeteor', 8)]
            player = PreviewPlayback(video, info)
            try:
                generation = player.play('rendered', 10, intervals, 0,
                                         stop_source_frame=14)
                frames, statuses = [], []
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    for kind, payload, event_generation in player.poll():
                        self.assertEqual(event_generation, generation)
                        (frames if kind == 'frame' else statuses).append(payload)
                    if statuses and statuses[-1]['state'] == 'ended':
                        break
                    time.sleep(.075)  # Simulate a busy Tk main thread.
                self.assertEqual([item['source_frame'] for item in frames],
                                 list(np.repeat(np.arange(10, 14), 4)))
                self.assertEqual(statuses[-1]['state'], 'ended')
                self.assertEqual(player.stats['dropped'], 0)
                # A new click replaces the previous bounded run and discards
                # all of its queued frames and terminal status.
                old_generation = player.play('source', 0, intervals, 1,
                                             stop_source_frame=20)
                new_generation = player.play('source', 24, intervals, 1,
                                             stop_source_frame=27)
                self.assertGreater(new_generation, old_generation)
                next_frames, next_status = collect(player, new_generation)
                self.assertEqual([item['source_frame'] for item in next_frames],
                                 [24, 25, 26])
                self.assertEqual(next_status[-1]['state'], 'ended')
            finally:
                player.close()

    def test_shared_decoder_gate_releases_after_pause_without_tk_wait(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video, 50)
            info = probe_video(video)
            gate = threading.Lock()
            player = PreviewPlayback(video, info, decoder_gate=gate)
            try:
                gate.acquire()
                generation = player.play('source', 0, [], 1)
                time.sleep(.08)
                self.assertFalse(any(kind == 'frame' for kind, _, _ in player.poll()))
                player.pause()  # Cancels a generation waiting for the gate.
                gate.release()
                generation = player.play('source', 0, [], 1)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    events = player.poll()
                    if any(kind == 'frame' and event_generation == generation
                           for kind, _, event_generation in events):
                        break
                    time.sleep(.005)
                else:
                    self.fail('playback did not open after gate release')
                self.assertTrue(gate.locked())
                player.pause()
                self.assertTrue(gate.acquire(timeout=2), 'pause did not release decoder gate')
                gate.release()
                self.assertFalse(any(kind == 'frame' for kind, _, _ in player.poll()))
            finally:
                player.close()

    def test_initial_decode_delay_does_not_skip_opening_or_source_meteor(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video, 60)
            info = probe_video(video)
            intervals = [VideoInterval(0, 20, 'nonmeteor', 8),
                         VideoInterval(20, 24, 'meteor', 1),
                         VideoInterval(24, 60, 'nonmeteor', 8)]
            original_capture = cv2.VideoCapture

            class SlowFirstGrab:
                def __init__(self, *args):
                    self.capture = original_capture(*args)
                    self.first = True

                def grab(self):
                    if self.first:
                        self.first = False
                        time.sleep(.35)
                    return self.capture.grab()

                def __getattr__(self, name):
                    return getattr(self.capture, name)

            with patch('video_preview_playback.cv2.VideoCapture', SlowFirstGrab):
                player = PreviewPlayback(video, info)
                try:
                    generation = player.play('source', 10, intervals, 1)
                    frames, statuses = collect(player, generation, limit=5)
                    self.assertTrue(statuses and statuses[-1]['state'] == 'ended')
                    source_frames = [item['source_frame'] for item in frames]
                    self.assertEqual(source_frames[:5], [10, 11, 12, 13, 14])
                    self.assertTrue(set(range(20, 24)).issubset(source_frames))
                finally:
                    player.close()

    def test_rendered_samples_match_export_mapping_and_protect_meteor(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video)
            info = probe_video(video)
            intervals = [VideoInterval(0, 4, 'nonmeteor', 2),
                         VideoInterval(4, 8, 'meteor', .25),
                         VideoInterval(8, 16, 'nonmeteor', 2)]
            expected = source_positions(intervals, 16, 25, 0)
            player = PreviewPlayback(video, info)
            try:
                generation = player.play('rendered', 3, intervals, 0)
                frames, statuses = collect(player, generation)
                self.assertTrue(statuses and statuses[-1]['state'] == 'ended', statuses)
                first = int(np.searchsorted(expected, 3))
                observed_indexes = [item['output_index'] for item in frames]
                self.assertEqual(observed_indexes, sorted(set(observed_indexes)))
                self.assertEqual(observed_indexes[0], first)
                self.assertEqual(observed_indexes[-1], len(expected) - 1)
                np.testing.assert_array_equal([item['source_position'] for item in frames],
                                              expected[observed_indexes])
                for item in frames:
                    self.assertAlmostEqual(float(item['image'].mean()),
                                           item['source_position'] * 12, delta=4.0)
                meteor = [item for item in frames if 4 <= item['source_frame'] < 8]
                self.assertEqual([item['source_frame'] for item in meteor],
                                 list(np.repeat(np.arange(4, 8), 4)))
                self.assertEqual([item['output_index'] for item in meteor],
                                 [i for i, position in enumerate(expected)
                                  if 4 <= position < 8])
                self.assertLessEqual(len(player._frames), 2)
                # The nonmeteor ramp uses the same fractional two-frame mix
                # as the full-resolution exporter, not nearest-frame display.
                fractional = [VideoInterval(0, 16, 'nonmeteor', 4)]
                next_generation = player.play('rendered', 0, fractional, .25)
                mixed, ending = collect(player, next_generation)
                self.assertTrue(ending and ending[-1]['state'] == 'ended')
                fractions = [item for item in mixed
                             if abs(item['source_position'] - round(item['source_position'])) > .01]
                self.assertTrue(fractions)
                for item in fractions:
                    self.assertAlmostEqual(float(item['image'].mean()),
                                           item['source_position'] * 12, delta=4.0)
            finally:
                player.close()
            self.assertFalse(player._worker.is_alive())

    def test_seek_pause_mode_change_and_close_discard_old_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'frames.avi'
            make_video(video, 32)
            info = probe_video(video)
            intervals = [VideoInterval(0, 32, 'nonmeteor', 1)]
            player = PreviewPlayback(video, info)
            try:
                first = player.play('source', 0, intervals, 1)
                time.sleep(.03)
                second = player.seek(20)
                self.assertGreater(second, first)
                frames, statuses = collect(player, second)
                self.assertTrue(statuses and statuses[-1]['state'] == 'ended', statuses)
                self.assertGreaterEqual(frames[0]['source_frame'], 20)
                paused = player.pause()
                sought = player.seek(5)
                self.assertGreater(sought, paused)
                self.assertFalse(player.is_playing)
                self.assertEqual(player.current_source_frame, 5)
                self.assertFalse(any(kind == 'frame' for kind, _, _ in player.poll()))
                third = player.play('rendered', 5, intervals, 1)
                frames, statuses = collect(player, third)
                self.assertTrue(frames and frames[0]['source_frame'] >= 5)
                self.assertTrue(statuses and statuses[-1]['state'] == 'ended')
            finally:
                player.close()
            self.assertFalse(player._worker.is_alive())


if __name__ == '__main__':
    unittest.main()
