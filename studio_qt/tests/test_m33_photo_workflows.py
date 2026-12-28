"""M3.3 screening, alignment, and composite regression suite.

Run with python -m unittest studio_qt.tests.test_m33_photo_workflows.
Set QT_QPA_PLATFORM=windows to drive the native Windows Qt event loop.
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from studio_qt.tests.acceptance_fixtures import isolate_environment
from studio_qt.tests.m33_align_checks import run_alignment_checks
from studio_qt.tests.m33_comp_checks import CompositeM33Checks
from studio_qt.tests.m33_screen_checks import ScreeningM33Checks


class AlignmentM33Checks(unittest.TestCase):
    def test_alignment_workbench_raw_geometry_and_mipmap(self):
        with TemporaryDirectory(prefix="m33-align-") as directory, patch.dict(os.environ):
            root = Path(directory)
            isolate_environment(root / "profile")
            result = run_alignment_checks(root)
        self.assertLess(result["half_size_centroid_error_px"], .5)
        self.assertEqual(result["alignment_lru_reads"], 2)
        self.assertTrue(result["pair_template_clone"])
        self.assertTrue(result["alignment_delete_roundtrip"])


def load_tests(loader, _tests, _pattern):
    """Isolate application settings and cache for every focused suite."""
    class IsolatedSuite(unittest.TestSuite):
        def run(self, result, debug=False):
            with TemporaryDirectory(prefix="m33-photo-workflows-") as directory, patch.dict(os.environ):
                isolate_environment(Path(directory))
                return super().run(result, debug)

    return IsolatedSuite(loader.loadTestsFromTestCase(case) for case in (
        ScreeningM33Checks, AlignmentM33Checks, CompositeM33Checks,
    ))
