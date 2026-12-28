"""Per-trajectory motion review and two-stage evidence regressions."""
import unittest
from dataclasses import asdict

import cv2
import numpy as np

from meteor_screening_core import (
    ScreeningCandidate, ScreeningResult, _retain_proxy_only_candidates,
    mark_temporal_repeats, screening_candidate_from_json,
)
from photo_continuous_light import moving_warm_light


def frame(index, *candidates, width=1000, height=700):
    return ScreeningResult(str(index), list(candidates), max((c.score for c in candidates), default=0),
                           analysis_width=width, analysis_height=height, sequence_index=index)


class TrackwiseTemporalTests(unittest.TestCase):
    def test_three_frame_motion_lowers_only_corresponding_track(self):
        motion = [ScreeningCandidate((100 + 160*i, 100), (300 + 160*i, 100), 92)
                  for i in range(3)]
        meteor = ScreeningCandidate((150, 350), (240, 410), 76)
        results = [frame(0, motion[0]), frame(1, motion[1], meteor), frame(2, motion[2])]
        mark_temporal_repeats(results, (700, 1000))
        self.assertEqual([candidate.score for candidate in motion], [49, 49, 49])
        self.assertEqual([candidate.detection_score for candidate in motion], [92, 92, 92])
        self.assertEqual([candidate.temporal_status for candidate in motion], ["continuous_motion"] * 3)
        self.assertEqual(meteor.score, 76)
        self.assertIs(results[1].candidates[0], meteor)
        self.assertEqual(results[1].score, 76)
        self.assertEqual(results[0].score, 49)
        self.assertEqual(screening_candidate_from_json(asdict(motion[1])).temporal_status,
                         "continuous_motion")

    def test_two_frame_hint_reorders_without_changing_score(self):
        a = ScreeningCandidate((100, 100), (300, 100), 90)
        b = ScreeningCandidate((190, 350), (240, 420), 86)
        c = ScreeningCandidate((260, 100), (460, 100), 88)
        results = [frame(0, a, b), frame(1, c)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertEqual(a.score, 90)
        self.assertEqual(a.temporal_status, "possible_motion")
        self.assertIs(results[0].candidates[0], b)
        self.assertEqual(results[0].score, 90)

    def test_repeated_optical_edge_requires_geometric_and_residual_agreement(self):
        edge = {"fixed_edge": .62, "fixed_edge_alignment": .61, "peak_delta": 6.}
        lobe = {**edge, "opposite_lobe": .44}
        a = ScreeningCandidate((250, 340), (275, 330), 68, physical_evidence=lobe)
        b = ScreeningCandidate((251, 340), (276, 331), 64, physical_evidence=edge)
        positive = ScreeningCandidate((290, 340), (315, 330), 73, physical_evidence=edge)
        marked = ScreeningCandidate((250, 340), (275, 330), 80,
                                    label="meteor", physical_evidence=lobe)
        ambiguous = [
            ScreeningCandidate((400, 350), (430, 357), 76, physical_evidence=edge),
            ScreeningCandidate((400, 350), (430, 357), 74, physical_evidence=edge),
        ]
        results = [frame(0, a, ambiguous[0]), frame(1, positive, ambiguous[1]), frame(2, b, marked)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertEqual((a.score, a.detection_score, a.temporal_status), (49, 68, "fixed_edge_review"))
        self.assertEqual((b.score, b.detection_score, b.temporal_status), (49, 64, "fixed_edge_review"))
        self.assertEqual([candidate.score for candidate in (positive, marked, *ambiguous)], [73, 80, 76, 74])
        self.assertEqual([r.fixed_position_repeats for r in results], [0, 0, 0])

    def test_three_warm_tracks_need_slow_capture_cadence_and_preserve_confirmations(self):
        frames = [np.full((192, 330, 3), 20, np.uint8) for _ in range(5)]
        for frame_image, x in zip(frames[1:4], (113, 145, 177)):
            cv2.line(frame_image, (x - 14, 92), (x + 14, 92), (128, 65, 24), 1)
        start, end = (131, 92), (159, 92)
        timing = lambda i: f"2026:12:14 22:38:{i * 8:02d}"
        self.assertTrue(moving_warm_light(frames, 2, start, end, timing))
        self.assertFalse(moving_warm_light(frames, 2, start, end, lambda i: f"2026:12:14 22:38:{i:02d}"))
        self.assertFalse(moving_warm_light(frames, 2, start, end, lambda _: ""))
        frames[3] = frames[0]
        self.assertFalse(moving_warm_light(frames, 2, start, end, timing))

        evidence = {"moving_warm_light": 1}
        matched = ScreeningCandidate(start, end, 66, physical_evidence=evidence)
        confirmed = ScreeningCandidate(start, end, 82, label="meteor", physical_evidence=evidence)
        same_photo = ScreeningCandidate((170, 110), (188, 125), 75)
        results = [frame(0, matched, same_photo), frame(1, confirmed)]
        mark_temporal_repeats(results, (192, 330))
        self.assertEqual((matched.score, matched.temporal_status), (49, "continuous_motion"))
        self.assertEqual((same_photo.score, confirmed.score), (75, 82))

    def test_mixed_analysis_sizes_use_same_image_position(self):
        a = ScreeningCandidate((100, 100), (300, 100), 91)
        b = ScreeningCandidate((520, 200), (920, 200), 91)
        c = ScreeningCandidate((420, 100), (620, 100), 91)
        results = [frame(0, a), frame(1, b, width=2000, height=1400), frame(2, c)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(item.temporal_status == "continuous_motion" for item in (a, b, c)))

    def test_refinement_missing_proxy_kept_below_auto_selection(self):
        first = frame(0, ScreeningCandidate((100, 100), (200, 100), 77))
        precise = frame(0, width=2000, height=1400)
        self.assertEqual(_retain_proxy_only_candidates(first, precise), 1)
        candidate = precise.candidates[0]
        self.assertEqual((candidate.start, candidate.end), ((200, 200), (400, 200)))
        self.assertEqual((candidate.score, candidate.detection_score, candidate.temporal_status),
                         (49, 77, "proxy_only"))
        self.assertEqual(precise.score, 49)
        self.assertEqual(_retain_proxy_only_candidates(first, precise), 0)
        mark_temporal_repeats([precise], (1400, 2000))
        self.assertEqual(precise.candidates[0].temporal_status, "proxy_only")

    def test_proxy_projection_clamps_out_of_range_geometry(self):
        first = frame(0, ScreeningCandidate((900, 700), (1100, 700), 70))
        precise = frame(0, width=2000, height=1400)
        self.assertEqual(_retain_proxy_only_candidates(first, precise), 1)
        self.assertEqual(precise.candidates[0].end, (1999, 1399))

    def test_proxy_provenance_survives_neighbor_motion_hint(self):
        proxy = ScreeningCandidate((100, 100), (300, 100), 49,
                                   detection_score=78, temporal_status="proxy_only")
        neighbor = ScreeningCandidate((260, 100), (460, 100), 75)
        results = [frame(0, proxy), frame(1, neighbor)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertEqual(proxy.temporal_status, "proxy_only")
        self.assertEqual(proxy.temporal_matches, 1)


if __name__ == "__main__":
    unittest.main()
