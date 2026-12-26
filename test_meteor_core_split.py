"""Headless import and shared-core parity checks."""
import subprocess
import sys
import unittest

import numpy as np

from meteor_composer_core import (Stroke, compose_source_roi, compose_meteor_sources,
    select_candidate_strokes)


class ComposerCoreTests(unittest.TestCase):
    def test_roi_helper_matches_direct_compositor(self):
        base = np.full((80, 80, 3), 900, np.uint16)
        source = base.copy()
        source[35:40, 14:66] = 26000
        strokes = [Stroke([(.2, .47), (.8, .47)], 9, 4)]
        settings = (True, False, 0, 0, '滤色', True, 100, 70, True)
        direct, alpha = compose_meteor_sources(source, source, base, strokes, *settings,
                                                background=base)
        shared, shared_alpha = compose_source_roi(source, source, base, strokes,
                                                   settings, base)
        np.testing.assert_array_equal(shared, direct)
        np.testing.assert_array_equal(shared_alpha, alpha)

    def test_threshold_keeps_manual_and_locked_in_order(self):
        manual = Stroke([(.1, .1), (.4, .1)], 7, 3)
        locked = Stroke([(.2, .2), (.5, .2)], 7, 3, locked=True, auto_score=20)
        low = Stroke([(.3, .3), (.6, .3)], 7, 3, auto_score=30)
        high = Stroke([(.4, .4), (.7, .4)], 7, 3, auto_score=80)
        self.assertEqual(select_candidate_strokes([manual, locked], [low, high], 55),
                         [high, manual, locked])

    def test_composite_command_import_does_not_import_tk(self):
        script = ("import sys; import meteor_cli_composite, meteor_composer_project, "
                  "meteor_composer_core; assert 'tkinter' not in sys.modules; "
                  "assert 'meteor_composer' not in sys.modules")
        result = subprocess.run([sys.executable, '-c', script],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
