"""Explicit reviews survive a new analysis; automatic proposals remain fresh."""
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
from collections import OrderedDict
from meteor_screening import MeteorScreeningWindow, ScreeningCandidate, ScreeningResult, merge_screening_user_reviews


class ScreeningReviewRetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='screening-review-retention-')
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name)
        self.path = str(self.source / 'frame.jpg')
        Path(self.path).touch()

    def result(self, candidates, *, path=None, score=95, width=200, height=100):
        return ScreeningResult(path or self.path, candidates, score,
                               analysis_width=width, analysis_height=height)

    def test_labels_manual_drawing_and_photo_decision_survive_but_auto_is_replaced(self):
        old = self.result([
            ScreeningCandidate((10, 10), (30, 10), 95, label='meteor', features=[1]),
            ScreeningCandidate((60, 10), (80, 10), 90, label='not_meteor'),
            ScreeningCandidate((20, 50), (50, 80), 100, label='meteor', manual=True),
            ScreeningCandidate((100, 20), (130, 20), 99),
        ])
        new = self.result([
            ScreeningCandidate((31, 10), (11, 10), 23, features=[2]),
            ScreeningCandidate((60, 10), (80, 10), 8),
            ScreeningCandidate((100, 75), (130, 75), 55),
        ], score=55)
        decisions, provenance = merge_screening_user_reviews(
            [new], [old], {self.path: 'reject'}, {self.path: 'manual'}, self.source)
        self.assertEqual((new.candidates[0].label, new.candidates[0].score, new.candidates[0].features), ('meteor', 23, [2]))
        self.assertEqual(new.candidates[1].label, 'not_meteor')
        self.assertEqual(new.candidates[2].label, '')
        self.assertTrue(new.candidates[3].manual)
        self.assertEqual(new.candidates[3].start, (20, 50))
        self.assertEqual(new.score, 55)
        self.assertFalse(any(candidate.start == (100, 20) for candidate in new.candidates))
        self.assertEqual(decisions, {self.path: 'reject'})
        self.assertEqual(provenance, {self.path: 'manual'})

    def test_resolution_change_and_reversed_endpoints_match_review(self):
        old = self.result([ScreeningCandidate((20, 10), (80, 40), 95, label='meteor')])
        new = self.result([ScreeningCandidate((160, 80), (40, 20), 41)], width=400, height=200, score=41)
        decisions, provenance = merge_screening_user_reviews([new], [old], {}, {}, self.source)
        self.assertEqual(len(new.candidates), 1)
        self.assertEqual(new.candidates[0].label, 'meteor')
        self.assertEqual(new.candidates[0].score, 41)
        self.assertEqual((decisions[self.path], provenance[self.path]), ('accept', 'candidate'))

    def test_nearby_other_track_does_not_inherit_negative_label(self):
        old = self.result([ScreeningCandidate((50, 10), (70, 10), 85, label='not_meteor')])
        new = self.result([ScreeningCandidate((50, 16), (70, 16), 92)], score=92)
        decisions, _ = merge_screening_user_reviews([new], [old], {self.path: 'reject'}, {self.path: 'candidate'}, self.source)
        self.assertEqual([candidate.label for candidate in new.candidates], ['', 'not_meteor'])
        self.assertEqual(decisions, {})
        self.assertEqual(new.score, 92)

    def test_matched_drawing_keeps_exact_endpoints_and_invalidates_other_geometry_features(self):
        old = self.result([ScreeningCandidate((10, 10), (30, 10), 100, label='meteor', manual=True)], width=1400, height=933)
        new = self.result([ScreeningCandidate((12, 10), (32, 10), 41, features=[2],
                                             classification_start=(12, 10), classification_end=(32, 10))], width=1400, height=933)
        merge_screening_user_reviews([new], [old], {}, {}, self.source)
        candidate = new.candidates[0]
        self.assertEqual((candidate.start, candidate.end), ((10, 10), (30, 10)))
        self.assertTrue(candidate.manual)
        self.assertEqual(candidate.features, [])
        self.assertIsNone(candidate.classification_start)
        self.assertIsNone(candidate.classification_end)

    def test_different_source_never_copies_same_named_photo_reviews(self):
        other = self.source / 'other'
        other.mkdir()
        old = self.result([ScreeningCandidate((10, 10), (30, 10), 95, label='meteor', manual=True)])
        new = self.result([ScreeningCandidate((10, 10), (30, 10), 42)], path=str(other/'frame.jpg'), score=42)
        decisions, _ = merge_screening_user_reviews([new], [old], {self.path: 'accept'}, {self.path: 'manual'}, other)
        self.assertEqual(new.candidates[0].label, '')
        self.assertFalse(new.candidates[0].manual)
        self.assertEqual(decisions, {})

    def test_partial_decode_failure_keeps_explicit_review_without_old_auto_proposals(self):
        old = self.result([ScreeningCandidate((10, 10), (30, 10), 95, label='meteor'),
                           ScreeningCandidate((60, 10), (80, 10), 99)])
        output = []
        decisions, provenance = merge_screening_user_reviews(output, [old], {self.path:'accept'}, {self.path:'manual'}, self.source, [self.path])
        self.assertEqual(len(output), 1)
        self.assertEqual(len(output[0].candidates), 1)
        self.assertEqual(output[0].candidates[0].label, 'meteor')
        self.assertEqual(output[0].score, 0)
        self.assertIn('读取失败', output[0].note)
        self.assertEqual((decisions[self.path], provenance[self.path]), ('accept', 'manual'))

    def test_analysis_error_keeps_reviews_and_old_version_action(self):
        old = self.result([ScreeningCandidate((10, 10), (30, 10), 95, label='meteor')])
        output = queue.Queue()
        output.put(('analysis_error', 1, str(self.source), 'synthetic failure', 'details'))
        window = SimpleNamespace(work_queue=output, analysis_generation=1, analysis_running=True,
                                 results=[old], files=[Path(self.path)], decisions={self.path:'reject'},
                                 decision_sources={self.path:'manual'}, results_algorithm_version='old-v9',
                                 analyze_button=MagicMock(), status=SimpleNamespace(set=MagicMock()), winfo_exists=lambda:False)
        with patch('meteor_screening.show_copyable_error'):
            MeteorScreeningWindow._poll_queue(window)
        self.assertIs(window.results[0], old)
        self.assertEqual(window.decisions, {self.path:'reject'})
        self.assertEqual(window.analyze_button.configure.call_args.kwargs['text'], '重新分析（算法已更新）')


if __name__=='__main__':
    unittest.main()
