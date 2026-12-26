from __future__ import annotations

import os
import unittest
from unittest import mock

import skyseg_child_env


class SkySegChildEnvTests(unittest.TestCase):
    def test_only_named_windows_child_sets_unconfigured_openblas(self):
        with mock.patch.object(skyseg_child_env.sys, "platform", "win32"), \
                mock.patch.object(skyseg_child_env.multiprocessing, "current_process") as current, \
                mock.patch.dict(os.environ, {}, clear=True):
            current.return_value.name = "MainProcess"
            self.assertFalse(skyseg_child_env.configure_skyseg_child_openblas())
            self.assertNotIn("OPENBLAS_NUM_THREADS", os.environ)
            current.return_value.name = "MeteorStudio-SkySeg"
            self.assertTrue(skyseg_child_env.configure_skyseg_child_openblas())
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            self.assertNotIn("OMP_NUM_THREADS", os.environ)

    def test_explicit_value_is_preserved(self):
        with mock.patch.object(skyseg_child_env.sys, "platform", "win32"), \
                mock.patch.object(skyseg_child_env.multiprocessing, "current_process") as current, \
                mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "4"}, clear=True):
            current.return_value.name = "MeteorStudio-SkySeg"
            self.assertFalse(skyseg_child_env.configure_skyseg_child_openblas())
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "4")

    def test_other_platform_is_unchanged(self):
        with mock.patch.object(skyseg_child_env.sys, "platform", "darwin"), \
                mock.patch.object(skyseg_child_env.multiprocessing, "current_process") as current, \
                mock.patch.dict(os.environ, {}, clear=True):
            current.return_value.name = "MeteorStudio-SkySeg"
            self.assertFalse(skyseg_child_env.configure_skyseg_child_openblas())
            self.assertNotIn("OPENBLAS_NUM_THREADS", os.environ)


if __name__ == "__main__":
    unittest.main()
