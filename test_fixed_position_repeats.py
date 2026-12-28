import unittest
from pathlib import Path

from meteor_composer_core import Stroke, drop_fixed_position_candidate_strokes
from meteor_detection import fixed_position_repeat_ids
from meteor_screening_core import (
    ScreeningCandidate,
    ScreeningResult,
    _continuous_moving_track_ids,
    mark_temporal_repeats,
    screening_result_from_json,
)


def _candidate(start=(100, 100), end=(300, 100), *, score=80, manual=False, label=""):
    return ScreeningCandidate(start, end, score, manual=manual, label=label)


def _result(sequence, candidate):
    return ScreeningResult(
        f"frame-{sequence}.jpg", [candidate], candidate.score,
        analysis_width=1000, analysis_height=700, sequence_index=sequence,
    )


class FixedPositionRepeatTests(unittest.TestCase):
    def test_three_stationary_frames_are_removed_and_counted_separately(self):
        results = [_result(index, _candidate()) for index in range(3)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(not result.candidates for result in results))
        self.assertEqual([result.fixed_position_repeats for result in results], [1, 1, 1])
        self.assertTrue(all("固定位置重复轨迹已排除 1 条" in result.note for result in results))

    def test_fixed_repeat_and_broken_plane_notes_are_combined(self):
        results = [_result(index, _candidate()) for index in range(3)]
        results[1].plane_count = 2
        mark_temporal_repeats(results, (700, 1000))
        self.assertIn("固定位置重复轨迹已排除 1 条", results[1].note)
        self.assertIn("检测到断续灯迹，请复查", results[1].note)

    def test_two_frames_do_not_remove_a_candidate(self):
        results = [_result(index, _candidate()) for index in range(2)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertEqual([len(result.candidates) for result in results], [1, 1])
        self.assertEqual([result.fixed_position_repeats for result in results], [0, 0])

    def test_same_direction_with_motion_is_not_a_fixed_position_match(self):
        results = [
            _result(0, _candidate((100, 100), (300, 100))),
            _result(1, _candidate((260, 100), (460, 100))),
            _result(2, _candidate((420, 100), (620, 100))),
        ]
        tracks = [
            {"id": id(candidate), "sequence": result.sequence_index,
             "start": (candidate.start[0] / 1000, candidate.start[1] / 700),
             "end": (candidate.end[0] / 1000, candidate.end[1] / 700)}
            for result in results for candidate in result.candidates
        ]
        self.assertEqual(fixed_position_repeat_ids(tracks), set())
        self.assertEqual(len(_continuous_moving_track_ids(results, 1220.0)), 3)

    def test_slow_drift_chain_cannot_assemble_a_stationary_three_frame_match(self):
        # A->B and B->C each sit within the registration allowance, but A->C
        # has moved too far.  A connected component would wrongly remove all.
        results = [
            _result(0, _candidate((100, 100), (300, 100))),
            _result(1, _candidate((130, 100), (330, 100))),
            _result(2, _candidate((160, 100), (360, 100))),
        ]
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(len(result.candidates) == 1 for result in results))
        self.assertEqual([result.fixed_position_repeats for result in results], [0, 0, 0])

    def test_small_registration_jitter_still_matches(self):
        results = [
            _result(0, _candidate((100, 100), (300, 100))),
            _result(1, _candidate((103, 102), (303, 102))),
            _result(2, _candidate((98, 101), (298, 101))),
        ]
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(not result.candidates for result in results))

    def test_incompatible_lengths_or_nonoverlap_do_not_match(self):
        short = [
            {"id": index, "sequence": index, "start": (0.20, 0.30), "end": (0.40, 0.30)}
            if index == 0 else
            {"id": index, "sequence": index, "start": (0.26, 0.30), "end": (0.34, 0.30)}
            for index in range(3)
        ]
        separated = [
            {"id": index, "sequence": index, "start": (0.10 + index * .31, .5), "end": (.25 + index * .31, .5)}
            for index in range(3)
        ]
        self.assertEqual(fixed_position_repeat_ids(short), set())
        self.assertEqual(fixed_position_repeat_ids(separated), set())

    def test_manual_and_confirmed_meteors_are_preserved(self):
        results = [_result(index, _candidate()) for index in range(3)]
        manual = _result(3, _candidate(manual=True))
        confirmed = _result(4, _candidate(label="meteor"))
        results.extend((manual, confirmed))
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(not result.candidates for result in results[:3]))
        self.assertEqual(len(manual.candidates), 1)
        self.assertEqual(len(confirmed.candidates), 1)

    def test_sequence_gaps_above_three_do_not_form_evidence(self):
        results = [_result(index, _candidate()) for index in (0, 4, 8)]
        mark_temporal_repeats(results, (700, 1000))
        self.assertTrue(all(len(result.candidates) == 1 for result in results))

    def test_old_checkpoint_result_defaults_fixed_repeat_count_to_zero(self):
        result = screening_result_from_json({
            "path": "legacy.jpg", "score": 55,
            "candidates": [{"start": [10, 10], "end": [60, 10], "score": 55}],
        })
        self.assertEqual(result.fixed_position_repeats, 0)

    def test_composer_batch_removes_fixed_cross_photo_candidates_only(self):
        files = [Path(f"frame-{index}.jpg") for index in range(4)]
        found = {
            str(files[index]): [Stroke([(.2, .3), (.6, .3)], 12, 6, auto_score=80)]
            for index in range(3)
        }
        single = Stroke([(.1, .8), (.4, .65)], 12, 6, auto_score=92)
        found[str(files[3])] = [single]
        self.assertEqual(drop_fixed_position_candidate_strokes(found, files), 3)
        self.assertEqual(found, {str(files[3]): [single]})


if __name__ == "__main__":
    unittest.main()
