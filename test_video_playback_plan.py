"""Pure simultaneous-playback timing and source-layer selection."""
import unittest
from dataclasses import dataclass

from video_playback_plan import build_playback_plan


@dataclass
class Info:
    fps: float = 20.0
    frames: int = 100


@dataclass
class Layer:
    frame: int


@dataclass
class Clip:
    start_frame: int
    layers: list[Layer]


class PlaybackPlanTests(unittest.TestCase):
    def test_static_and_moving_plans_only_build_needed_schedules(self):
        base = Clip(20, [Layer(20), Layer(21)])
        other = Clip(70, [Layer(70), Layer(71), Layer(72)])
        rejected = Clip(24, [Layer(24)])
        clips = [base, other]
        static = build_playback_plan(Info(), clips, None)
        self.assertIsNone(static.base_clip)
        self.assertEqual(static.output_frames, 23)
        self.assertEqual(static.static_schedule[0], [base.layers[0], other.layers[0]])
        self.assertIsNone(static.overlay_schedule)
        self.assertEqual(static.natural_removal, {})

        moving = build_playback_plan(Info(), clips, 20, [rejected])
        self.assertIs(moving.base_clip, base)
        self.assertEqual((moving.base_start, moving.base_end, moving.onset), (10, 40, 10))
        self.assertEqual(moving.output_frames, 30)
        self.assertIsNone(moving.static_schedule)
        self.assertEqual(moving.overlay_schedule[0], [other.layers[0]])
        self.assertEqual(moving.natural_removal[24], [rejected.layers[0]])
        self.assertEqual(moving.natural_removal[70], [other.layers[0]])
        self.assertNotIn(20, moving.natural_removal)
        self.assertEqual(moving.persistent_order, (base, other))

    def test_retention_does_not_build_unused_static_frame_schedule(self):
        clip = Clip(3, [Layer(3)])
        plan = build_playback_plan(Info(), [clip], None, retain_finished=True)
        self.assertIsNone(plan.static_schedule)
        self.assertEqual(plan.persistent_order, (clip,))

    def test_rejects_unknown_base_and_clamps_clip_to_source(self):
        clip = Clip(98, [Layer(98)])
        plan = build_playback_plan(Info(), [clip], 98)
        self.assertEqual((plan.base_start, plan.base_end, plan.output_frames), (88, 100, 12))
        with self.assertRaises(ValueError):
            build_playback_plan(Info(), [clip], 99)


if __name__ == "__main__":
    unittest.main()
